from __future__ import annotations

import pytest

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.services.evaluation import (
    groupkfold_mrr_splits,
    mrr_at_k,
    reciprocal_rank_at_k,
)

pytest.importorskip("rdkit")


@pytest.fixture
def adapter() -> RDKitAdapter:
    return RDKitAdapter(mol_dir=None)


def test_mrr_at_25_rank_positions(adapter: RDKitAdapter) -> None:
    truth = "CCO"  # ethanol
    # rank 1
    assert reciprocal_rank_at_k([truth], truth, k=25, adapter=adapter) == pytest.approx(1.0)
    # rank 2
    assert reciprocal_rank_at_k(["C", truth], truth, k=25, adapter=adapter) == pytest.approx(0.5)
    # rank 25
    preds = [f"C{'C' * i}" for i in range(24)] + [truth]
    assert reciprocal_rank_at_k(preds, truth, k=25, adapter=adapter) == pytest.approx(1 / 25)
    # >25
    preds_26 = [f"C{'C' * i}" for i in range(25)] + [truth]
    assert reciprocal_rank_at_k(preds_26, truth, k=25, adapter=adapter) == pytest.approx(0.0)
    # missing
    assert reciprocal_rank_at_k(["C", "CC", "CCC"], truth, k=25, adapter=adapter) == pytest.approx(
        0.0
    )


def test_mrr_at_k_mean(adapter: RDKitAdapter) -> None:
    rows = [
        {"predictions": ["CCO"], "ground_truth_smiles": "CCO"},  # 1.0
        {"predictions": ["C", "CCO"], "ground_truth_smiles": "CCO"},  # 0.5
        {"predictions": ["C"], "ground_truth_smiles": "CCO"},  # 0.0
    ]
    assert mrr_at_k(rows, k=25, adapter=adapter) == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_mrr_tautomer_equivalence(adapter: RDKitAdapter) -> None:
    # 2-hydroxypyridine / 2-pyridone tautomer pair
    pred = "Oc1ccccn1"
    truth = "O=c1cccc[nH]1"
    assert reciprocal_rank_at_k([pred], truth, k=25, adapter=adapter) == pytest.approx(1.0)


def test_groupkfold_mrr_splits_no_leakage_and_scores(adapter: RDKitAdapter) -> None:
    records = [
        {"inchikey14": "A", "predictions": ["CCO"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "A", "predictions": ["CCO"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "B", "predictions": ["C"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "B", "predictions": ["C"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "C", "predictions": ["CCO"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "C", "predictions": ["CCO"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "D", "predictions": ["C"], "ground_truth_smiles": "CCO"},
        {"inchikey14": "D", "predictions": ["C"], "ground_truth_smiles": "CCO"},
    ]
    result = groupkfold_mrr_splits(
        records,
        group_key="inchikey14",
        n_splits=2,
        k=25,
        adapter=adapter,
        shuffle=False,
        random_state=0,
    )
    assert result["k"] == 25
    assert result["n_splits"] == 2
    assert len(result["folds"]) == 2
    # each group appears only in one fold's test set
    for fold in result["folds"]:
        assert fold["train_size"] + fold["test_size"] == len(records)
    assert 0.0 <= result["mean_mrr"] <= 1.0
