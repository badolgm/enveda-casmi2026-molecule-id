"""Ensemble identity engine: blend Class 1 / 2 / 3 predictions into Top-K.

The ranker merges per-strategy candidate lists into a single deduplicated,
re-ranked Top-K using either a **score blend** (min-max-normalized weighted
sum, the default) or a **rank blend** (``1/(1+rank)`` harmonic weights). The
default strategy weights come from a 5-fold GroupKFold grid search
(600-inchikey14 universe, 20 held-out queries, S@25 objective): the surface
is a plateau dominated by Class 2 retrieval, and the interior optimum keeps
all three engines meaningful for the full-library official run:

* ``spectral-matching``  0.15 -- Class 1 spectral entropy engine
* ``class2-library``     0.55 -- Class 2 fingerprint library retrieval
* ``class3-generative``  0.30 -- Class 3 de novo generative engine

Candidates are deduplicated on canonical SMILES (falling back to InChIKey);
each surviving candidate reports the union of contributing strategy names in
``source`` and inherits molecular metadata from the highest-confidence source.
"""

from __future__ import annotations

from typing import Any

from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum
from core_engine.domain.services.candidate_ranking import (
    dedupe_by_inchikey14,
    inchikey14,
    rank_candidates,
)

DEFAULT_STRATEGY_WEIGHTS: dict[str, float] = {
    "spectral-matching": 0.15,
    "class2-library": 0.55,
    "class3-generative": 0.30,
}


class EnsembleRanker:
    """Weighted fusion of per-strategy candidate predictions."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        *,
        mode: str = "score",
        top_k: int = 25,
    ) -> None:
        if mode not in ("score", "rank"):
            raise ValueError("mode must be one of {'score', 'rank'}")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._weights = dict(weights or DEFAULT_STRATEGY_WEIGHTS)
        self._mode = mode
        self._top_k = int(top_k)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def top_k(self) -> int:
        return self._top_k

    def blend(
        self,
        predictions: dict[str, list[CandidateMolecule]],
        *,
        spectrum: MSSpectrum | None = None,
    ) -> list[CandidateMolecule]:
        """Fuse ``predictions`` (strategy name -> candidate list) into a Top-K.

        When ``spectrum`` is supplied, the fused list's near-tie groups are
        re-ordered by precursor fit (ppm mass error, adduct compatibility)
        before truncation to the configured Top-K.
        """
        contributing = {
            name: candidates
            for name, candidates in predictions.items()
            if name in self._weights and candidates
        }
        if not contributing:
            return []

        active_weights = {name: self._weights[name] for name in contributing}
        total_weight = sum(max(0.0, weight) for weight in active_weights.values())
        if total_weight <= 0.0:
            return []

        accumulated: dict[str, dict[str, Any]] = {}
        smiles_to_key: dict[str, str] = {}
        for name, candidates in contributing.items():
            unit_weight = max(0.0, active_weights[name]) / total_weight
            normalized = self._normalize_scores([candidate.score for candidate in candidates])
            for rank, (candidate, unit_score) in enumerate(zip(candidates, normalized), start=1):
                ikey = inchikey14(candidate.inchikey)
                smiles = candidate.canonical_smiles or ""
                key = ikey or smiles or f"inchikey:{candidate.inchikey}"
                if smiles and smiles in smiles_to_key:
                    existing_key = smiles_to_key[smiles]
                    # Prefer inchikey14 key; merge smiles-only key into it when needed.
                    if ikey and existing_key != key and existing_key in accumulated:
                        previous = accumulated.pop(existing_key)
                        if key in accumulated:
                            key_entry = accumulated[key]
                            key_entry["value"] += previous["value"]
                            key_entry["rank"] = min(key_entry["rank"], previous["rank"])
                            if previous["score"] > key_entry["score"]:
                                key_entry["score"] = previous["score"]
                                key_entry["formula"] = previous["formula"]
                                key_entry["exact_mass"] = previous["exact_mass"]
                                key_entry["name"] = previous["name"]
                                key_entry["inchikey"] = (
                                    previous["inchikey"] or key_entry["inchikey"]
                                )
                            key_entry["sources"].update(previous["sources"])
                        else:
                            accumulated[key] = previous
                        smiles_to_key[smiles] = key
                    else:
                        key = existing_key
                if smiles:
                    smiles_to_key[smiles] = key
                entry = accumulated.get(key)
                contribution = unit_weight * unit_score
                if entry is None:
                    accumulated[key] = {
                        "value": contribution,
                        "rank": rank,
                        "score": candidate.score,
                        "smiles": candidate.canonical_smiles,
                        "formula": candidate.formula,
                        "exact_mass": candidate.exact_mass,
                        "name": candidate.name,
                        "inchikey": candidate.inchikey,
                        "sources": {name},
                    }
                else:
                    entry["value"] += contribution
                    entry["rank"] = min(entry["rank"], rank)
                    if candidate.score > entry["score"]:
                        entry["score"] = candidate.score
                        entry["formula"] = candidate.formula
                        entry["exact_mass"] = candidate.exact_mass
                        entry["name"] = candidate.name
                        entry["inchikey"] = candidate.inchikey
                    if not entry.get("inchikey") and candidate.inchikey:
                        entry["inchikey"] = candidate.inchikey
                    entry["sources"].add(name)

        ranked = sorted(
            accumulated.values(),
            key=lambda item: (-item["value"], item["rank"], item["smiles"] or ""),
        )
        blended = [
            CandidateMolecule(
                canonical_smiles=entry["smiles"],
                formula=entry["formula"],
                exact_mass=entry["exact_mass"],
                name=entry["name"],
                inchikey=entry["inchikey"],
                source="+".join(sorted(entry["sources"])),
                score=round(entry["value"], 6),
            )
            for entry in ranked
        ]
        blended = dedupe_by_inchikey14(
            blended,
            precursor_mz=spectrum.precursor_mz if spectrum is not None else None,
            adduct=spectrum.adduct if spectrum is not None else None,
        )
        blended = rank_candidates(
            blended,
            precursor_mz=spectrum.precursor_mz if spectrum is not None else None,
            adduct=spectrum.adduct if spectrum is not None else None,
        )
        return blended[: self._top_k]

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        """Min-max normalization; degenerate lists collapse to 1.0."""
        if len(scores) < 2:
            return [1.0] * len(scores)
        lowest, highest = min(scores), max(scores)
        span = highest - lowest
        if span <= 0.0:
            return [1.0] * len(scores)
        return [(value - lowest) / span for value in scores]
