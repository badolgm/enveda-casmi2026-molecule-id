"""Evaluation helpers for CASMI 2026 local validation.

Implements MRR@k using tautomer-aware InChIKey14 exact match (RDKit) and
GroupKFold split helpers that enforce no structure-group leakage.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.services.validator import GroupKFold, assert_no_group_leakage


def canonical_inchikey14(
    smiles: str,
    adapter: RDKitAdapter,
    *,
    tautomer_aware: bool = True,
) -> str:
    """Return the tautomer-aware InChIKey14 connectivity block for ``smiles``."""
    return adapter.inchikey14(smiles, tautomer_aware=tautomer_aware)


def reciprocal_rank_at_k(
    predictions: Sequence[str],
    ground_truth_smiles: str,
    *,
    k: int = 25,
    adapter: RDKitAdapter,
    tautomer_aware: bool = True,
) -> float:
    """Reciprocal rank of the first correct InChIKey14 match within top-k.

    Returns ``1/rank`` for rank in 1..k, else ``0.0``.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    truth = canonical_inchikey14(ground_truth_smiles, adapter, tautomer_aware=tautomer_aware)
    if not truth:
        return 0.0
    seen: set[str] = set()
    rank = 0
    for smiles in predictions:
        value = str(smiles or "").strip()
        if not value:
            continue
        try:
            predicted = canonical_inchikey14(value, adapter, tautomer_aware=tautomer_aware)
        except Exception:
            continue
        if not predicted or predicted in seen:
            continue
        seen.add(predicted)
        rank += 1
        if predicted == truth:
            return 1.0 / rank if rank <= k else 0.0
        if rank >= k:
            break
    return 0.0


def mrr_at_k(
    rows: Sequence[tuple[Sequence[str], str] | dict[str, Any]],
    *,
    k: int = 25,
    adapter: RDKitAdapter,
    tautomer_aware: bool = True,
    predictions_key: str = "predictions",
    ground_truth_key: str = "ground_truth_smiles",
) -> float:
    """Mean Reciprocal Rank at k over prediction/ground-truth rows."""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        if isinstance(row, dict):
            predictions = row[predictions_key]
            ground_truth = row[ground_truth_key]
        else:
            predictions, ground_truth = row
        total += reciprocal_rank_at_k(
            predictions,
            str(ground_truth),
            k=k,
            adapter=adapter,
            tautomer_aware=tautomer_aware,
        )
    return total / len(rows)


def groupkfold_mrr_splits(
    records: Sequence[dict[str, Any]],
    *,
    group_key: str = "inchikey14",
    predictions_key: str = "predictions",
    ground_truth_key: str = "ground_truth_smiles",
    n_splits: int = 5,
    k: int = 25,
    adapter: RDKitAdapter,
    shuffle: bool = True,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Evaluate MRR@k over GroupKFold splits grouped by structure key.

    Each fold asserts there is no group leakage before scoring.
    """
    groups = [records[index][group_key] for index in range(len(records))]
    splitter = GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    fold_scores: list[dict[str, Any]] = []
    for fold_index, (train_indices, test_indices) in enumerate(splitter.split(groups=groups)):
        assert_no_group_leakage(groups, train_indices, test_indices)
        test_rows = [records[index] for index in test_indices]
        score = mrr_at_k(
            test_rows,
            k=k,
            adapter=adapter,
            predictions_key=predictions_key,
            ground_truth_key=ground_truth_key,
        )
        fold_scores.append(
            {
                "fold": fold_index,
                "train_size": len(train_indices),
                "test_size": len(test_indices),
                "mrr": score,
            }
        )
    mean_mrr = sum(item["mrr"] for item in fold_scores) / len(fold_scores) if fold_scores else 0.0
    return {"k": k, "n_splits": n_splits, "mean_mrr": mean_mrr, "folds": fold_scores}
