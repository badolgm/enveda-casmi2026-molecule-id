from __future__ import annotations

import pytest

from core_engine.services.validator import (
    GroupKFold,
    assert_no_group_leakage,
    grouped_cv_splits,
)

GROUPS = [
    "c1",
    "c1",
    "c1",
    "a1",
    "a1",
    "b1",
    "b1",
    "b1",
    "b1",
    "d1",
    "d1",
]


def test_groupkfold_has_no_structure_leakage() -> None:
    splitter = GroupKFold(n_splits=3, shuffle=False)
    splits = list(splitter.split(groups=GROUPS))
    assert len(splits) == 3
    for train_indices, test_indices in splits:
        assert_no_group_leakage(GROUPS, train_indices, test_indices)
        training_groups = {GROUPS[index] for index in train_indices}
        test_groups = {GROUPS[index] for index in test_indices}
        assert not (training_groups & test_groups)


def test_groupkfold_every_group_appears_exactly_once_as_test() -> None:
    splitter = GroupKFold(n_splits=3, shuffle=False)
    splits = list(splitter.split(groups=GROUPS))
    combined_test = [index for _, test_indices in splits for index in test_indices]
    assert sorted(combined_test) == sorted(range(len(GROUPS)))


def test_groupkfold_is_deterministic_with_seed() -> None:
    first = list(GroupKFold(n_splits=3, random_state=7).split(groups=GROUPS))
    second = list(GroupKFold(n_splits=3, random_state=7).split(groups=GROUPS))
    assert first == second


def test_groupkfold_requires_groups() -> None:
    with pytest.raises(ValueError):
        list(GroupKFold(n_splits=2).split(X=range(10)))


def test_groupkfold_rejects_fewer_than_two_splits() -> None:
    with pytest.raises(ValueError):
        GroupKFold(n_splits=1)


def test_grouped_cv_splits_helper_yields_balanced_folds() -> None:
    splits = list(grouped_cv_splits(GROUPS, n_splits=4, random_state=1))
    assert len(splits) == 4
    test_sizes = [len(test_indices) for _, test_indices in splits]
    largest_group = max(len([g for g in GROUPS if g == label]) for label in set(GROUPS))
    assert max(test_sizes) - min(test_sizes) <= largest_group


def test_assert_no_group_leakage_raises_on_leak() -> None:
    groups = ["a", "a", "b", "b"]
    with pytest.raises(AssertionError):
        assert_no_group_leakage(groups, train_indices=[0, 1], test_indices=[2, 1])
