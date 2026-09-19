from __future__ import annotations

import random
from collections import OrderedDict
from collections.abc import Generator, Sequence
from typing import Hashable


class GroupKFold:
    """Group-aware K-Fold cross-validation that prevents structure leakage.

    Every index sharing the same ``groups`` label (e.g. an ``inchikey14``
    structure key) is placed into exactly one fold, so no molecular backbone
    appears in both the training and validation partitions of any split.
    This mirrors ``sklearn.model_selection.GroupKFold`` without the numpy/sklearn
    dependency: groups are shuffled (optionally seeded) and greedily packed into
    folds by total member count to keep folds size-balanced.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        shuffle: bool = True,
        random_state: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Return the configured number of split iterations."""
        return self.n_splits

    @staticmethod
    def _group_indices(groups: Sequence) -> OrderedDict:
        mapping: OrderedDict = OrderedDict()
        for index, label in enumerate(groups):
            mapping.setdefault(label, []).append(index)
        return mapping

    def split(
        self,
        X=None,
        y=None,
        groups: Sequence | None = None,
    ) -> Generator[tuple[list[int], list[int]], None, None]:
        """Yield ``(train_indices, test_indices)`` pairs, one per fold.

        ``groups`` is required: each value is the structure key (e.g.
        ``inchikey14``) shared by all rows of one molecule.
        """
        if groups is None:
            raise ValueError(
                "groups is required for GroupKFold: pass the per-row "
                "structure key (e.g. inchikey14)."
            )
        mapping = self._group_indices(groups)
        unique_labels = list(mapping.keys())
        rng = random.Random(self.random_state)
        if self.shuffle:
            rng.shuffle(unique_labels)

        fold_totals = [0] * self.n_splits
        fold_labels: list[list] = [[] for _ in range(self.n_splits)]
        for label in unique_labels:
            fold = min(range(self.n_splits), key=lambda index: fold_totals[index])
            fold_labels[fold].append(label)
            fold_totals[fold] += len(mapping[label])

        indices = list(range(len(groups)))
        for test_labels in fold_labels:
            test_members = set(test_labels)
            train_indices = [index for index in indices if groups[index] not in test_members]
            test_indices = [index for index in indices if groups[index] in test_members]
            yield train_indices, test_indices


def grouped_cv_splits(
    groups: Sequence[str],
    n_splits: int = 5,
    *,
    shuffle: bool = True,
    random_state: int | None = None,
) -> Generator[tuple[list[int], list[int]], None, None]:
    """Convenience wrapper yielding GroupKFold splits for a structure-key array."""
    fold = GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return fold.split(groups=groups)  # type: ignore[return-value]


def assert_no_group_leakage(
    groups: Sequence[Hashable],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
) -> None:
    """Raise ``AssertionError`` when a group leaks across folds.

    Useful as a guard inside evaluation pipelines to fail loudly if a molecule
    appears in both the training and validation partitions.
    """
    training_groups = {groups[index] for index in train_indices}
    leaked = {groups[index] for index in test_indices} & training_groups
    if leaked:
        raise AssertionError(f"Structure leakage detected across folds: {leaked}.")
