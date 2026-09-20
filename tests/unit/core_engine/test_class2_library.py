"""Unit tests for the Class 2 fingerprint library engine and RDKit fingerprint utils."""

from __future__ import annotations

import math

import pytest

from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.infrastructure.data_sources.in_memory_repositories import (
    InMemoryCandidateRepository,
    InMemorySpectrumRepository,
    MOCK_CANDIDATES,
)
from core_engine.infrastructure.ml_models.class2_library import Class2LibraryStrategy
from core_engine.infrastructure.ml_models.registry import build_strategy_registry

pytest.importorskip("rdkit")


@pytest.fixture
def adapter() -> RDKitAdapter:
    return RDKitAdapter(mol_dir=None)


@pytest.fixture
def library() -> InMemoryCandidateRepository:
    return InMemoryCandidateRepository()


@pytest.fixture
def spectra() -> InMemorySpectrumRepository:
    return InMemorySpectrumRepository()


QUERCETIN = MOCK_CANDIDATES[11]  # O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12
CAFFEINE = MOCK_CANDIDATES[1]  # Cn1cnc2c1c(=O)n(C)c(=O)n2C


# --------------------------------------------------------------------------- #
# RDKit fingerprint utilities
# --------------------------------------------------------------------------- #
def test_smiles_to_morgan_fp_is_2048_bit_and_deterministic(adapter: RDKitAdapter) -> None:
    fp_a = adapter.smiles_to_morgan_fp("CCO", radius=2, n_bits=2048)
    fp_b = adapter.smiles_to_morgan_fp("CCO", radius=2, n_bits=2048)
    assert fp_a.GetNumBits() == 2048
    assert fp_a == fp_b
    assert set(fp_a.GetOnBits()) == adapter.morgan_bit_set("CCO")


def test_smiles_to_maccs_keys_167_bits(adapter: RDKitAdapter) -> None:
    fp = adapter.smiles_to_maccs_keys("CCO")
    assert fp.GetNumBits() == 167
    assert adapter.tanimoto_similarity(fp, fp) == pytest.approx(1.0)


def test_tanimoto_similarity_range_symmetry_and_identity(adapter: RDKitAdapter) -> None:
    ethanol = adapter.smiles_to_morgan_fp("CCO")
    pyridine = adapter.smiles_to_morgan_fp("c1ccncc1")
    assert adapter.tanimoto_similarity(
        ethanol, adapter.smiles_to_morgan_fp("CCO")
    ) == pytest.approx(1.0)
    sim = adapter.tanimoto_similarity(ethanol, pyridine)
    assert 0.0 <= sim < 1.0
    assert sim == pytest.approx(adapter.tanimoto_similarity(pyridine, ethanol))


def test_tanimoto_similarity_matches_manual_formula(adapter: RDKitAdapter) -> None:
    a_bits = set(adapter.smiles_to_morgan_fp("CCO", n_bits=128).GetOnBits())
    b_bits = set(adapter.smiles_to_morgan_fp("CCN", n_bits=128).GetOnBits())
    manual = len(a_bits & b_bits) / len(a_bits | b_bits)
    computed = adapter.tanimoto_similarity(
        adapter.smiles_to_morgan_fp("CCO", n_bits=128),
        adapter.smiles_to_morgan_fp("CCN", n_bits=128),
    )
    assert computed == pytest.approx(manual)


def test_tanimoto_similarities_vectorized_aligned_with_per_pair(adapter: RDKitAdapter) -> None:
    query = adapter.smiles_to_morgan_fp(QUERCETIN["smiles"])
    fingerprints = [adapter.smiles_to_morgan_fp(m["smiles"]) for m in MOCK_CANDIDATES]
    bulk = adapter.tanimoto_similarities(query, fingerprints)
    assert len(bulk) == len(fingerprints)
    assert bulk[0] >= 0.0
    for index, fingerprint in enumerate(fingerprints):
        assert bulk[index] == pytest.approx(adapter.tanimoto_similarity(query, fingerprint))


def test_explicit_bit_vect_rebuild_roundtrip(adapter: RDKitAdapter) -> None:
    bits = {0, 5, 300, 2047}
    rebuilt = adapter.explicit_bit_vect(bits, n_bits=2048)
    assert rebuilt.GetNumBits() == 2048
    assert set(rebuilt.GetOnBits()) == bits


# --------------------------------------------------------------------------- #
# Class 2 strategy: identity and ranking
# --------------------------------------------------------------------------- #
def test_strategy_name() -> None:
    assert (
        Class2LibraryStrategy(candidate_repository=InMemoryCandidateRepository([])).name
        == "class2-library"
    )


def test_strategy_rejects_out_of_range_tanimoto_weight(
    library: InMemoryCandidateRepository,
) -> None:
    with pytest.raises(ValueError):
        Class2LibraryStrategy(candidate_repository=library, tanimoto_weight=1.5)


def test_strategy_peak_hash_fingerprint_deterministic_and_spectrum_distinct(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    strategy = Class2LibraryStrategy(candidate_repository=library)
    quercetin = spectra.get_by_id("casmi2026_mock_001")
    caffeine = spectra.get_by_id("casmi2026_mock_002")
    fp_a = strategy.predict_fingerprint(quercetin)
    fp_b = strategy.predict_fingerprint(quercetin)
    assert fp_a == fp_b and fp_a
    assert fp_a != strategy.predict_fingerprint(caffeine)


def test_strategy_ranks_mass_exact_structure_match_first(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    spectrum = spectra.get_by_id("casmi2026_mock_001")  # quercetin (precursor 303.0499)
    strategy = Class2LibraryStrategy(
        candidate_repository=library,
        precursor_tolerance_ppm=20.0,
        tanimoto_weight=0.7,
    )
    hits = strategy.predict(spectrum, top_k=5)
    assert len(hits) == 5
    assert hits[0].canonical_smiles == QUERCETIN["smiles"]
    scores = [candidate.score for candidate in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert hits[0].source == "mock-library"


def test_strategy_precursor_gate_with_zero_tanimoto_weight(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    spectrum = spectra.get_by_id("casmi2026_mock_002")  # caffeine (precursor 195.0877)
    strategy = Class2LibraryStrategy(
        candidate_repository=library,
        precursor_tolerance_ppm=20.0,
        tanimoto_weight=0.0,
    )
    hits = strategy.predict(spectrum, top_k=3)
    best = hits[0]
    assert best.name == "Caffeine"
    ppm_error = best.mass_error_ppm(spectrum.precursor_mz, spectrum.adduct)
    assert ppm_error < 20.0
    assert best.score == pytest.approx(math.exp(-((ppm_error / 20.0) ** 2)))


class _EmptyCandidateRepository:
    """Duck-typed candidate port with no records."""

    def __init__(self) -> None:
        self._candidates: list[CandidateMolecule] = []

    def list_all(self, limit: int | None = None) -> list[CandidateMolecule]:
        return list(self._candidates)

    def search_by_precursor_mz(
        self, precursor_mz, adduct, tolerance_ppm
    ) -> list[CandidateMolecule]:
        return []


def test_strategy_top_k_caps_output_and_empty_library_is_safe(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    strategy = Class2LibraryStrategy(candidate_repository=library)
    spectrum = spectra.get_by_id("casmi2026_mock_001")
    assert len(strategy.predict(spectrum, top_k=100)) == len(MOCK_CANDIDATES)
    empty = Class2LibraryStrategy(candidate_repository=_EmptyCandidateRepository())
    assert empty.predict(spectrum, top_k=5) == []


class _NeighbourSource:
    """Fake MolecularModelPort returning one fixed spectral neighbour."""

    def __init__(self, neigbour: CandidateMolecule) -> None:
        self._neighbour = neigbour

    def predict(self, spectrum, top_k: int) -> list[CandidateMolecule]:
        return [self._neighbour]


def test_spectral_voting_biases_toward_neighbour_structure(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    neighbour = CandidateMolecule(
        canonical_smiles=QUERCETIN["smiles"],
        formula=QUERCETIN["formula"],
        exact_mass=QUERCETIN["exact_mass"],
        name=QUERCETIN["name"],
        source="neighbour",
    )
    strategy = Class2LibraryStrategy(
        candidate_repository=library,
        spectral_model=_NeighbourSource(neighbour),
        precursor_tolerance_ppm=20.0,
        tanimoto_weight=0.7,
        min_bit_coverage=0.5,
    )
    hits = strategy.predict(spectra.get_by_id("casmi2026_mock_001"), top_k=3)
    assert hits[0].canonical_smiles == QUERCETIN["smiles"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)


def test_registry_wires_class2_with_spectral_model(
    adapter: RDKitAdapter,
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    strategies = build_strategy_registry(
        library,
        chemoinformatics=adapter,
        spectral_reference_repository=spectra,
    )
    strategy = strategies["class2-library"]
    assert strategy.name == "class2-library"
    hits = strategy.predict(spectra.get_by_id("casmi2026_mock_001"), top_k=5)
    assert len(hits) == 5
    assert hits[0].canonical_smiles == QUERCETIN["smiles"]


def test_strategy_reuses_fingerprint_cache_across_queries(
    adapter: RDKitAdapter,
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
    monkeypatch,
) -> None:
    cache: dict[str, set[int]] = {}
    strategy = Class2LibraryStrategy(
        chemoinformatics=adapter,
        candidate_repository=library,
        fingerprint_cache=cache,
    )
    calls = {"n": 0}
    morgan_bit_set = adapter.morgan_bit_set

    def counting(smiles: str, *, radius: int = 2, n_bits: int = 2048) -> set[int]:
        calls["n"] += 1
        return morgan_bit_set(smiles, radius=radius, n_bits=n_bits)

    monkeypatch.setattr(adapter, "morgan_bit_set", counting)
    spectrum = spectra.get_by_id("casmi2026_mock_001")
    strategy.predict(spectrum, top_k=5)
    first = calls["n"]
    assert first > 0 and cache
    strategy.predict(spectrum, top_k=5)
    assert calls["n"] == first, "fingerprints must be served from the cache"
    assert QUERCETIN["smiles"] in cache


def test_strategy_precursor_window_gates_candidates(
    library: InMemoryCandidateRepository,
    spectra: InMemorySpectrumRepository,
) -> None:
    spectrum = spectra.get_by_id("casmi2026_mock_001")  # precursor 303.0499
    permissive = Class2LibraryStrategy(candidate_repository=library, precursor_window_ppm=20000.0)
    narrow = Class2LibraryStrategy(candidate_repository=library, precursor_window_ppm=10.0)
    all_hits = permissive.predict(spectrum, top_k=100)
    narrow_hits = narrow.predict(spectrum, top_k=100)
    assert 0 < len(narrow_hits) < len(all_hits)
    for hit in narrow_hits:
        assert hit.mass_error_ppm(spectrum.precursor_mz, spectrum.adduct) <= 10.0
    assert narrow_hits[0].canonical_smiles == QUERCETIN["smiles"]
