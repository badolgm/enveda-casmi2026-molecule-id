"""CASMI Class 3 strategy: de novo generative candidate synthesis.

A rules-based, chemistry-light generative engine that produces plausible
SMILES hypotheses directly from the query:

1. **Fragment reassembly via neutral losses** (`annotate_neutral_losses`): every
   fragment peak below the precursor defines an experimental neutral loss
   (``precursor - fragment``); the loss m/z is annotated against a vocabulary of
   common gas-phase losses (H2O, CO, CO2, NH3, ...), which fingerprints the
   functional groups likely present (e.g. loss of CO2 implies an acid/carboxylate,
   loss of NH3 implies an amine/ammonium centre).

2. **Formula-gated reassembly and scaffold recall** (`enumerate_formulas` +
   ``_assemble_candidates`` + ``_rule_candidates``): a bounded CHNOPS ``{C, H, N,
   O, S}`` enumeration restores the molecular formulae consistent with the
   adduct-aware neutral mass within a ppm window; scaffolds are greedily grown
   bond-by-bond with functional-group fragments until their exact mass lands
   near a target formula, and the scaffold vocabulary itself is recalled and
   mass/flag-gated. Outcome SMILES are canonicalised and validated.

3. **RDKit mutation fallback** (``_mutate_seed``): when the reference library
   retrieval returns low similarity scores, the top library hits -- or the best
   scaffolds -- are mutated with deterministic single-point RDKit edits (aromatic
   N insertion, halogen functionalisation) to produce novel analogues, which are
   validated, deduplicated and scored by precursor mass agreement.

Candidates are ranked by ``score = confidence * exp(-(ppm_error / tolerance)**2)``
(adduct-aware) and the top-``k`` returned with the stable ``class3-generative``
source tag. The module is usable without RDKit (it then returns no structure
candidates) but degrades gracefully and never raises on missing checkpoints.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import re
from typing import Any

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import CandidateRepositoryPort
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum
from core_engine.domain.services.candidate_ranking import rank_deduped_candidates
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import (
    RDKitAdapter,
    RdkitUnavailableError,
)

LOGGER = logging.getLogger("core_engine.infrastructure.ml_models.class3_generative")

# Common gas-phase neutral losses keyed by name -> exact monoisotopic mass (Da).
NEUTRAL_LOSS_FORMULAS: dict[str, float] = {
    "NH3": 17.026549,
    "H2O": 18.010565,
    "HF": 20.006229,
    "C2H4": 28.031300,
    "CO": 27.994915,
    "CH2O": 30.010565,
    "CH4O": 32.026215,
    "HCl": 35.976678,
    "CO2": 43.989830,
    "C2H4O": 44.026215,
    "NO2": 45.992904,
    "C2H4O2": 60.021129,
    "SO2": 63.961901,
    "HCN": 27.010899,
}

# Functional-group implication of each annotated loss (element presence hints).
LOSS_ELEMENT_HINTS: dict[str, set[str]] = {
    "H2O": {"O"},
    "CO": {"O"},
    "CO2": {"O"},
    "CH2O": {"O"},
    "CH4O": {"O"},
    "C2H4O": {"O"},
    "C2H4O2": {"O"},
    "NH3": {"N"},
    "NO2": {"N"},
    "HCN": {"N"},
}

# Small structural scaffold vocabulary used for rules-based reassembly.
SCAFFOLD_SMILES: tuple[str, ...] = (
    "c1ccccc1",
    "c1ccncc1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2c(c1)ccc[nH]2",
    "c1ccccc1O",
    "O=C(O)c1ccccc1",
    "O=C1CCCCC1",
    "O=c1ccccc1O",
    "C1COCC1",
    "C1CCCCC1",
    "C1CC1",
    "CCN1CCCC1",
    "CN1CCOCC1",
    "OCCN(C)C",
    "O=CCc1ccccc1",
    "NCc1ccccc1",
    "OCCc1ccccc1",
    "CCCCCC",
    "CC(C)(C)C",
    "O=C(O)CC(O)=O",
)

# Single-open-valence functional-group fragments used to grow scaffolds bond-by-bond
# toward an enumerated target formula (the "reassembly" half of fragment-reassembly).
# The leading atom of each fragment acquires one external single bond.
FRAGMENT_SMILES: tuple[str, ...] = (
    "O",
    "N",
    "F",
    "Cl",
    "Br",
    "CO",
    "CN",
    "CC",
    "C=O",
    "C(=O)O",
    "C(=O)N",
    "C#N",
    "C#C",
    "CCl",
    "CF",
    "CBr",
)

_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


class Class3GenerativeStrategy(MolecularModelPort):
    """Generate and rank de novo structure hypotheses from the query spectrum."""

    name = "class3-generative"

    def __init__(
        self,
        checkpoint_path: str | None = None,
        model: Any = None,
        *,
        chemoinformatics: RDKitAdapter | None = None,
        candidate_repository: CandidateRepositoryPort | None = None,
        spectral_model: MolecularModelPort | None = None,
        precursor_tolerance_ppm: float = 20.0,
        formula_tolerance_ppm: float = 25.0,
        loss_tolerance_ppm: float = 15.0,
        mutation_threshold: float = 0.35,
        max_enumerated_formulas: int = 30,
        max_rule_candidates: int = 20,
        max_assemble_formulas: int = 1,
        max_assemble_scaffolds: int = 3,
        max_assemble_groups: int = 5,
        max_assemble_candidates: int = 12,
        mutations_per_seed: int = 2,
        max_mutation_seeds: int = 10,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._model = model
        self._chemoinformatics = chemoinformatics or RDKitAdapter(mol_dir="")
        self._candidate_repository = candidate_repository
        self._spectral_model = spectral_model
        self._precursor_tolerance_ppm = precursor_tolerance_ppm
        self._formula_tolerance_ppm = formula_tolerance_ppm
        self._loss_tolerance_ppm = loss_tolerance_ppm
        self._mutation_threshold = mutation_threshold
        self._max_enumerated_formulas = max_enumerated_formulas
        self._max_rule_candidates = max_rule_candidates
        self._max_assemble_formulas = max_assemble_formulas
        self._max_assemble_scaffolds = max_assemble_scaffolds
        self._max_assemble_groups = max_assemble_groups
        self._max_assemble_candidates = max_assemble_candidates
        self._mutations_per_seed = mutations_per_seed
        self._max_mutation_seeds = max_mutation_seeds
        self._formula_cache: dict[int, list[tuple[str, float, float]]] = {}
        self._rdkit_warned = False

    def _warn_rdkit_unavailable_once(self, context: str) -> None:
        if not self._rdkit_warned:
            LOGGER.warning(
                "RDKit unavailable (%s); Class 3 will use RDKit-free fallback.",
                context,
            )
            self._rdkit_warned = True

    def _safe_rdkit(self):
        if not self._chemoinformatics.is_available:
            self._warn_rdkit_unavailable_once("not installed")
            return None
        try:
            return self._chemoinformatics.rdkit
        except RdkitUnavailableError:
            self._warn_rdkit_unavailable_once("import failed")
            return None

    # ------------------------------------------------------------------ #
    # MolecularModelPort
    # ------------------------------------------------------------------ #
    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        """Generate, score, deduplicate and rank up to ``top_k`` candidate structures."""
        neutral_mass = spectrum.precursor_neutral_mass
        loss_notes = self.annotate_neutral_losses(spectrum)
        loss_elements = self._loss_elements(loss_notes)
        formulas = self.enumerate_formulas(neutral_mass)
        self._quiet_rdkit()

        try:
            rules = self._rule_candidates(formulas, loss_elements)
            assembled = self._assemble_candidates(formulas, loss_elements)
        except RdkitUnavailableError:
            self._warn_rdkit_unavailable_once("structure synthesis")
            return []

        try:
            mutations = self._mutation_candidates(spectrum, formulas, loss_elements)
        except RdkitUnavailableError:
            self._warn_rdkit_unavailable_once("mutation generation")
            mutations = []
        except Exception as error:
            LOGGER.warning(
                "Class 3 mutation generation failed; continuing without mutations: %s", error
            )
            mutations = []
        generated: list[tuple[str, float]] = list(rules) + list(assembled)
        try:
            generated.extend(
                (smiles, score * self._precursor_gate(smiles, neutral_mass))
                for smiles, score in mutations
            )
        except RdkitUnavailableError:
            self._warn_rdkit_unavailable_once("precursor gate")
        except Exception as error:
            LOGGER.warning(
                "Class 3 mutation scoring failed; continuing without mutations: %s", error
            )

        accumulated: dict[str, dict[str, Any]] = {}
        for smiles, score in generated:
            entry = accumulated.get(smiles)
            if entry is None or score > entry["score"]:
                accumulated[smiles] = {
                    "score": score,
                    "smiles": smiles,
                    "formula": self._formula_or_empty(smiles),
                    "exact_mass": self._mass_or_zero(smiles),
                }

        ranked = sorted(accumulated.values(), key=lambda item: item["score"], reverse=True)
        candidates = [
            CandidateMolecule(
                canonical_smiles=entry["smiles"],
                formula=entry["formula"],
                exact_mass=round(entry["exact_mass"], 6),
                name=None,
                inchikey=self._inchikey_or_none(entry["smiles"]),
                source=self.name,
                score=round(entry["score"], 6),
            )
            for entry in ranked
        ]
        return rank_deduped_candidates(
            candidates,
            precursor_mz=spectrum.precursor_mz,
            adduct=spectrum.adduct,
        )[:top_k]

    # ------------------------------------------------------------------ #
    # Neutral-loss fragment reassembly
    # ------------------------------------------------------------------ #
    def annotate_neutral_losses(self, spectrum: MSSpectrum) -> list[dict[str, float]]:
        """Annotate fragment peaks as gas-phase neutral losses of the precursor.

        Returns a list (best name per loss, deduplicated) of
        ``{"mz", "loss_mz", "loss", "ppm"}`` entries.
        """
        precursor = spectrum.precursor_mz
        hits: dict[str, dict[str, float]] = {}
        for peak in spectrum.peaks:
            if peak.mz >= precursor - 1e-3:
                continue
            loss_mz = precursor - peak.mz
            best_name, best_ppm = None, float("inf")
            for name, formula_mass in NEUTRAL_LOSS_FORMULAS.items():
                ppm = abs(loss_mz - formula_mass) / formula_mass * 1e6
                if ppm < best_ppm:
                    best_name, best_ppm = name, ppm
            if best_name is not None and best_ppm <= self._loss_tolerance_ppm:
                previous = hits.get(best_name)
                if previous is None or best_ppm < previous["ppm"]:
                    hits[best_name] = {
                        "mz": peak.mz,
                        "loss_mz": loss_mz,
                        "loss": best_name,
                        "ppm": best_ppm,
                    }
        return [hits[name] for name in sorted(hits)]

    def enumerate_formulas(
        self,
        neutral_mass: float,
        *,
        tolerance_ppm: float | None = None,
        max_results: int | None = None,
    ) -> list[tuple[str, float, float]]:
        """Enumerate CHNOPS {C,H,N,O,S} formulae matching the neutral mass.

        Returns ``[(formula, exact_mass, ppm_error)]`` sorted by |ppm|.
        Results are memoized per rounded neutral mass.
        """
        tolerance = tolerance_ppm if tolerance_ppm is not None else self._formula_tolerance_ppm
        limit = max_results if max_results is not None else self._max_enumerated_formulas
        cache_key = round(neutral_mass, 3)
        cached = self._formula_cache.get(cache_key)
        if cached is not None:
            return cached[:limit]

        results: list[tuple[float, str, float, float]] = []
        tol_da = neutral_mass * tolerance * 1e-6
        max_c = min(int(neutral_mass / 12.0), 90)
        for c_count in range(max_c + 1):
            non_h_c = 12.0 * c_count
            if non_h_c - neutral_mass > tol_da:
                continue
            max_o = min(int((neutral_mass - non_h_c) / 16.0), 20)
            for o_count in range(max_o + 1):
                non_h_co = non_h_c + 15.994915 * o_count
                if non_h_co - neutral_mass > tol_da:
                    continue
                max_n = min(int((neutral_mass - non_h_co) / 14.0), 8)
                for n_count in range(max_n + 1):
                    non_h_conn = non_h_co + 14.003074 * n_count
                    if non_h_conn - neutral_mass > tol_da:
                        continue
                    for s_count in range(3):
                        non_h = non_h_conn + 31.972071 * s_count
                        remaining = neutral_mass - non_h
                        if remaining < -tol_da:
                            continue
                        h_count = int(round(remaining / 1.007825))
                        if h_count < 0:
                            continue
                        cloud = 2 * c_count + 2 + n_count - h_count
                        if cloud < 0 or cloud % 2 != 0:
                            continue
                        mass = non_h + 1.007825 * h_count
                        if abs(mass - neutral_mass) > tol_da:
                            continue
                        if not (c_count or h_count or o_count or n_count or s_count):
                            continue
                        formula = self._formula_string(c_count, h_count, n_count, o_count, s_count)
                        ppm = (mass - neutral_mass) / neutral_mass * 1e6
                        results.append((abs(ppm), formula, mass, ppm))
        results.sort(key=lambda item: (item[0], item[1], item[3]))
        parsed = [(formula, mass, ppm) for _, formula, mass, ppm in results[:limit]]
        self._formula_cache[cache_key] = parsed
        return parsed

    def _rule_candidates(
        self, formulas: list[tuple[str, float, float]], loss_elements: set[str]
    ) -> list[tuple[str, float]]:
        """Scaffold-vocabulary recall with formula + loss-signature gating."""
        reference = {formula: mass for formula, mass, _ in formulas}
        candidates: list[tuple[str, float]] = []
        rdkit = self._chemoinformatics.rdkit if self._chemoinformatics.is_available else None
        if rdkit is None:
            return candidates
        for scaffolds in SCAFFOLD_SMILES:
            canonical = self._canonical_or_none(scaffolds)
            if not canonical:
                continue
            mass = self._mass_or_zero(canonical)
            if not mass:
                continue
            min_ppm = min(
                (abs(mass - target) / target * 1e6 for target in reference.values()),
                default=float("inf"),
            )
            base = 0.5 * math.exp(-((min_ppm / self._formula_tolerance_ppm) ** 2))
            formula = self._formula_or_empty(canonical)
            if min_ppm < self._formula_tolerance_ppm * 8 and self._satisfies_loss_elements(
                formula, loss_elements
            ):
                base += 0.10
            if min_ppm < 10.0:
                base += 0.15
            candidates.append((canonical, min(0.95, base)))
        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[: self._max_rule_candidates]

    def _assemble_candidates(
        self, formulas: list[tuple[str, float, float]], loss_elements: set[str]
    ) -> list[tuple[str, float]]:
        """Grow scaffolds with fragments toward the enumerated target formulae."""
        rdkit = self._chemoinformatics.rdkit if self._chemoinformatics.is_available else None
        if rdkit is None or not formulas:
            return []
        scored: dict[str, float] = {}
        for formula, target_mass, _ in formulas[: self._max_assemble_formulas]:
            light = [
                scaffold
                for scaffold in SCAFFOLD_SMILES
                if self._mass_or_zero(self._canonical_or_none(scaffold) or "") <= target_mass
            ]
            for scaffold in light[: self._max_assemble_scaffolds]:
                current = self._canonical_or_none(scaffold)
                if not current:
                    continue
                for _ in range(self._max_assemble_groups):
                    current_mass = self._mass_or_zero(current)
                    current_ppm = abs(current_mass - target_mass) / target_mass * 1e6
                    if current_ppm <= self._formula_tolerance_ppm:
                        break
                    best_smiles, best_ppm = None, float("inf")
                    for fragment in FRAGMENT_SMILES:
                        for site in self._attachment_sites(current, rdkit):
                            grown = self._attach_fragment(current, site, fragment)
                            if grown is None:
                                continue
                            grown_ppm = (
                                abs(self._mass_or_zero(grown) - target_mass) / target_mass * 1e6
                            )
                            if grown_ppm < best_ppm:
                                best_smiles, best_ppm = grown, grown_ppm
                    if best_smiles is None or best_ppm >= current_ppm:
                        break
                    current = best_smiles
                final_ppm = abs(self._mass_or_zero(current) - target_mass) / target_mass * 1e6
                elem_score = self._element_gap(current, formula)
                mass_gate = math.exp(-((final_ppm / 8000.0) ** 2))
                score = 0.55 * (0.35 + 0.65 * elem_score) * mass_gate
                if self._satisfies_loss_elements(self._formula_or_empty(current), loss_elements):
                    score += 0.10
                if final_ppm < self._formula_tolerance_ppm:
                    score += 0.10
                scored[current] = max(scored.get(current, 0.0), min(0.95, score))
        ranked = sorted(scored.items(), key=lambda item: item[1], reverse=True)
        return [(smiles, score) for smiles, score in ranked if score > 0.0][
            : self._max_assemble_candidates
        ]

    def _element_gap(self, smiles: str, target_formula: str) -> float:
        """Elemental-composition proximity of a candidate to the target formula."""
        target_counts = {
            element: int(count or 1) for element, count in _ELEMENT_RE.findall(target_formula)
        }
        current_counts = {
            element: int(count or 1)
            for element, count in _ELEMENT_RE.findall(self._formula_or_empty(smiles))
        }
        total_gap = sum(
            abs(target_counts.get(element, 0) - current_counts.get(element, 0))
            for element in ("C", "H", "N", "O", "S")
        )
        return math.exp(-total_gap / 4.0)

    def _attachment_sites(self, smiles: str, rdkit: dict) -> list[int]:
        """Indices of heavy atoms that may accept one additional fragment bond."""
        molecule = rdkit["MolFromSmiles"](smiles)
        if molecule is None:
            return []
        sites = [
            atom.GetIdx()
            for atom in molecule.GetAtoms()
            if atom.GetAtomicNum() != 1 and (atom.GetTotalNumHs() >= 1 or atom.GetIsAromatic())
        ]
        return sites[:4]

    def _attach_fragment(
        self, base_smiles: str, site_index: int, fragment_smiles: str
    ) -> str | None:
        """Bond a fragment to a scaffold site, sanitise, return canonical SMILES."""
        rdkit = self._safe_rdkit()
        if rdkit is None:
            return None
        try:
            base = rdkit["MolFromSmiles"](base_smiles)
            fragment = rdkit["MolFromSmiles"](fragment_smiles)
            if base is None or fragment is None:
                return None
            rw_mol = rdkit["Chem"].RWMol(base)
            mapping: dict[int, int] = {}
            for atom in fragment.GetAtoms():
                mapping[atom.GetIdx()] = rw_mol.AddAtom(rdkit["Chem"].Atom(atom.GetSymbol()))
            for bond in fragment.GetBonds():
                rw_mol.AddBond(
                    mapping[bond.GetBeginAtomIdx()],
                    mapping[bond.GetEndAtomIdx()],
                    bond.GetBondType(),
                )
            rw_mol.AddBond(site_index, mapping[0], rdkit["Chem"].BondType.SINGLE)
            grown = rw_mol.GetMol()
            rdkit["Chem"].SanitizeMol(grown)
            return rdkit["Chem"].MolToSmiles(grown, isomericSmiles=True)
        except Exception:  # valence/fragmentation failures must not abort generation
            return None

    def _mutation_candidates(
        self,
        spectrum: MSSpectrum,
        formulas: list[tuple[str, float, float]],
        loss_elements: set[str],
    ) -> list[tuple[str, float]]:
        """Library-driven analogue generation when retrieval confidence is low."""
        seeds: list[tuple[str, float]] = []
        if self._spectral_model is not None:
            try:
                library_hits = self._spectral_model.predict(
                    spectrum, top_k=self._max_mutation_seeds
                )
            except Exception as error:  # spectral scoring must not break generation
                LOGGER.warning("Library retrieval failed: %s", error)
                library_hits = []
            if library_hits and library_hits[0].score < self._mutation_threshold:
                seeds = [
                    (hit.canonical_smiles, 0.0) for hit in library_hits if hit.canonical_smiles
                ]
        if not seeds and formulas:
            seeds = [
                (canonical, score)
                for canonical, score in self._rule_candidates(formulas, loss_elements)[
                    : self._max_mutation_seeds
                ]
            ]
        rng = self._rng(spectrum.spectrum_id)
        mutated: set[str] = set()
        for smiles, _ in seeds[: self._max_mutation_seeds]:
            for _ in range(self._mutations_per_seed):
                candidate = self._single_mutation(smiles, rng)
                if candidate and candidate != smiles:
                    mutated.add(candidate)
        return [(smiles, 0.55) for smiles in sorted(mutated)]

    def _single_mutation(self, smiles: str, rng: random.Random) -> str | None:
        """Apply one deterministic single-point RDKit edit to ``smiles``."""
        rdkit = self._safe_rdkit()
        if rdkit is None:
            return None
        try:
            molecule = rdkit["MolFromSmiles"](smiles)
            if molecule is None:
                return None
            rw_mol = rdkit["Chem"].RWMol(molecule)
            edits: list[tuple[str, int]] = []
            aromatic_carbons = [
                index
                for index, atom in enumerate(rw_mol.GetAtoms())
                if atom.GetIsAromatic() and atom.GetAtomicNum() == 6
            ]
            hidro_carbons = [
                index
                for index, atom in enumerate(rw_mol.GetAtoms())
                if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0
            ]
            for _ in range(8):
                prefix = rng.choice(("arom_n", "add_F", "add_Cl", "add_Br"))
                if prefix == "arom_n" and aromatic_carbons:
                    edits.append(("arom_n", rng.choice(aromatic_carbons)))
                elif prefix == "add_F" and hidro_carbons:
                    edits.append(("add_F", rng.choice(hidro_carbons)))
                elif prefix == "add_Cl" and hidro_carbons:
                    edits.append(("add_Cl", rng.choice(hidro_carbons)))
                elif prefix == "add_Br" and hidro_carbons:
                    edits.append(("add_Br", rng.choice(hidro_carbons)))
                if edits:
                    break
            if not edits:
                return None
            edit_type, atom_index = edits[0]
            if edit_type == "arom_n":
                rw_mol.GetAtomWithIdx(atom_index).SetAtomicNum(7)
            else:
                symbol = edit_type.rsplit("_", 1)[1]
                new_index = rw_mol.GetNumAtoms()
                new_atom = rdkit["Chem"].Atom(symbol)
                rw_mol.AddAtom(new_atom)
                rw_mol.AddBond(atom_index, new_index, rdkit["Chem"].BondType.SINGLE)
            edited = rw_mol.GetMol()
            rdkit["Chem"].SanitizeMol(edited)
            return rdkit["Chem"].MolToSmiles(edited, isomericSmiles=True)
        except Exception:  # any RDKit sanitisation/valence failure -> keep the seed
            return None

    # ------------------------------------------------------------------ #
    # Small scoring / conversion helpers
    # ------------------------------------------------------------------ #
    def _quiet_rdkit(self) -> None:
        """Silence RDKit's stderr stream for the parse-and-discard generation loops."""
        try:
            if self._chemoinformatics.is_available:
                self._chemoinformatics.rdkit["Chem"].RDLogger.DisableLog("rdApp.*")
        except Exception:  # never block generation on logging
            pass

    def _precursor_gate(
        self, smiles: str, neutral_mass: float, tolerance_ppm: float = 50.0
    ) -> float:
        mass = self._mass_or_zero(smiles)
        if not mass:
            return 0.0
        ppm = abs(mass - neutral_mass) / neutral_mass * 1e6
        return math.exp(-((ppm / tolerance_ppm) ** 2))

    def _satisfies_loss_elements(self, formula: str, loss_elements: set[str]) -> bool:
        if not loss_elements:
            return True
        counts = {element: int(count or 1) for element, count in _ELEMENT_RE.findall(formula)}
        return all(element in counts and counts[element] > 0 for element in loss_elements)

    def _loss_elements(self, loss_notes: list[dict[str, float]]) -> set[str]:
        return {
            element for note in loss_notes for element in LOSS_ELEMENT_HINTS.get(note["loss"], ())
        }

    def _formula_string(self, c: int, h: int, n: int, o: int, s: int) -> str:
        parts: list[str] = []
        if c:
            parts.append(f"C{c}" if c > 1 else "C")
        if h:
            parts.append(f"H{h}" if h > 1 else "H")
        for symbol, count in (("N", n), ("O", o), ("S", s)):
            if count:
                parts.append(f"{symbol}{count}" if count > 1 else symbol)
        return "".join(parts)

    def _canonical_or_none(self, smiles: str) -> str | None:
        try:
            return self._chemoinformatics.canonicalize(smiles)
        except (RdkitUnavailableError, ValueError):
            return None

    def _mass_or_zero(self, smiles: str) -> float:
        try:
            return float(self._chemoinformatics.exact_mass(smiles))
        except (RdkitUnavailableError, ValueError):
            return 0.0

    def _formula_or_empty(self, smiles: str) -> str:
        try:
            return str(self._chemoinformatics.formula(smiles))
        except (RdkitUnavailableError, ValueError):
            return ""

    def _inchikey_or_none(self, smiles: str) -> str | None:
        try:
            return str(self._chemoinformatics.inchikey(smiles))
        except (RdkitUnavailableError, ValueError):
            return None

    @staticmethod
    def _rng(spectrum_id: str) -> random.Random:
        digest = hashlib.md5(str(spectrum_id).encode("utf-8")).hexdigest()
        return random.Random(int(digest[:8], 16))
