"""Leakage-aware split assignment for anomaly and supervised experiments."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .schema import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    SPLIT_COLUMN,
    STATUS_COLUMN,
    UNSEEN_FAMILIES,
)


def feature_group_ids(frame: pd.DataFrame) -> pd.Series:
    """Group equal model-input vectors, including rows whose NaNs align."""
    return frame.groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroup().astype("int64")


def leakage_group_ids(frame: pd.DataFrame) -> pd.Series:
    """Join rows sharing a session or an identical model-input vector.

    Connected components ensure both constraints hold even when duplicate
    feature vectors link otherwise separate sessions.
    """
    if "session_id" not in frame:
        raise ValueError("Session IDs are required before creating grouped splits")
    if frame["session_id"].isna().any():
        raise ValueError("session_id must not contain missing values")

    feature_ids = feature_group_ids(frame).to_numpy()
    session_ids, _ = pd.factorize(frame["session_id"], sort=False)
    parent = np.arange(len(frame), dtype=np.int64)
    rank = np.zeros(len(frame), dtype=np.uint8)

    def find(item: int) -> int:
        root = item
        while parent[root] != root:
            root = int(parent[root])
        while parent[item] != item:
            next_item = int(parent[item])
            parent[item] = root
            item = next_item
        return root

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            parent[left_root] = right_root
        elif rank[left_root] > rank[right_root]:
            parent[right_root] = left_root
        else:
            parent[right_root] = left_root
            rank[left_root] += 1

    for tokens in (feature_ids, session_ids):
        first_row: dict[int, int] = {}
        for row, token in enumerate(tokens):
            token = int(token)
            if token in first_row:
                union(row, first_row[token])
            else:
                first_row[token] = row

    roots = np.fromiter((find(row) for row in range(len(frame))), dtype=np.int64, count=len(frame))
    return pd.Series(pd.factorize(roots, sort=False)[0], index=frame.index, name="leakage_group")


def _random_group_assignment(
    group_sizes: pd.Series,
    ratios: Mapping[str, float],
    rng: np.random.Generator,
) -> dict[int, str]:
    names = list(ratios)
    if set(names) != {"train", "validation", "test"}:
        raise ValueError("ratios must define exactly train, validation, and test")
    proportions = np.asarray([ratios[name] for name in names], dtype=float)
    if not np.isclose(proportions.sum(), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {proportions.sum()}")
    if np.any(proportions <= 0):
        raise ValueError("Every split ratio must be positive")

    group_ids = group_sizes.index.to_numpy()
    shuffled = rng.permutation(group_ids)
    targets = proportions * int(group_sizes.sum())
    assigned_rows = np.zeros(len(names), dtype=np.int64)
    assignment: dict[int, str] = {}
    for group_id in shuffled:
        size = int(group_sizes.loc[group_id])
        # Greedily fill the split with the largest remaining row-count deficit.
        deficits = targets - assigned_rows
        split_index = int(np.argmax(deficits))
        assignment[int(group_id)] = names[split_index]
        assigned_rows[split_index] += size
    return assignment


def _with_assignment(
    frame: pd.DataFrame,
    groups: pd.Series,
    fixed: pd.Series,
    ratios: Mapping[str, float],
    rng: np.random.Generator,
) -> pd.Series:
    group_frame = pd.DataFrame({"group": groups, "fixed": fixed}, index=frame.index)
    # Every connected session/feature group must have one fixed-or-random policy.
    fixed_by_group = group_frame.groupby("group", sort=False)["fixed"].agg(
        lambda values: values.dropna().iloc[0] if values.notna().any() else None
    )
    group_sizes = groups.value_counts(sort=False)
    random_sizes = group_sizes.loc[fixed_by_group[fixed_by_group.isna()].index]
    random_assignment = _random_group_assignment(random_sizes, ratios, rng)
    group_assignment = {
        int(group_id): (str(fixed_by_group.loc[group_id])
                        if pd.notna(fixed_by_group.loc[group_id])
                        else random_assignment[int(group_id)])
        for group_id in group_sizes.index
    }
    return groups.map(group_assignment).rename(SPLIT_COLUMN)


def make_anomaly_splits(
    frame: pd.DataFrame,
    *,
    ratios: Mapping[str, float],
    seed: int,
) -> pd.DataFrame:
    """Train/validate on benign only; reserve all malicious flows for test."""
    groups = leakage_group_ids(frame)
    fixed = pd.Series(pd.NA, index=frame.index, dtype="string")
    # _with_assignment promotes every row in a mixed-label feature group to test.
    fixed.loc[frame[LABEL_COLUMN].eq(1)] = "test"
    split = _with_assignment(frame, groups, fixed, ratios, np.random.default_rng(seed))
    return _attach_and_validate(frame, groups, split, mode="anomaly")


def make_supervised_splits(
    frame: pd.DataFrame,
    *,
    ratios: Mapping[str, float],
    seed: int,
    unseen_families: tuple[str, ...] = UNSEEN_FAMILIES,
) -> pd.DataFrame:
    """Split benign/known families; keep every unseen family in test only."""
    groups = leakage_group_ids(frame)
    unseen_rows = frame["family"].isin(unseen_families)
    fixed = pd.Series(pd.NA, index=frame.index, dtype="string")
    unseen_groups = set(groups.loc[unseen_rows])
    fixed.loc[groups.isin(unseen_groups)] = "test"
    split = _with_assignment(frame, groups, fixed, ratios, np.random.default_rng(seed))
    return _attach_and_validate(
        frame, groups, split, mode="supervised", unseen_families=unseen_families
    )


def _attach_and_validate(
    frame: pd.DataFrame,
    groups: pd.Series,
    split: pd.Series,
    *,
    mode: str,
    unseen_families: tuple[str, ...] = UNSEEN_FAMILIES,
) -> pd.DataFrame:
    result = frame.copy()
    result[SPLIT_COLUMN] = split.to_numpy()
    assignment_count = result.assign(_group=groups.to_numpy()).groupby("_group")[SPLIT_COLUMN].nunique()
    if assignment_count.gt(1).any():
        raise AssertionError("A session/feature leakage group crossed data splits")
    if mode == "anomaly":
        if not result.loc[result[SPLIT_COLUMN].isin(["train", "validation"]), LABEL_COLUMN].eq(0).all():
            raise AssertionError("Anomaly train/validation must contain benign flows only")
        if not result.loc[result[LABEL_COLUMN].eq(1), SPLIT_COLUMN].eq("test").all():
            raise AssertionError("All malicious anomaly-evaluation flows must be in test")
    elif mode == "supervised":
        if not result.loc[result["family"].isin(unseen_families), SPLIT_COLUMN].eq("test").all():
            raise AssertionError("Unseen families must be test-only")
    return result


def split_summary(frame: pd.DataFrame) -> dict:
    """Compact row and family counts for a split-annotated frame."""
    counts = (
        frame.groupby([SPLIT_COLUMN, "dataset", STATUS_COLUMN, "family"], sort=True)
        .size()
        .reset_index(name="flows")
    )
    grouped = leakage_group_ids(frame)
    features = feature_group_ids(frame)
    return {
        "rows": int(len(frame)),
        "unique_leakage_groups": int(grouped.nunique()),
        "unique_feature_groups": int(features.nunique()),
        "rows_repeating_an_existing_feature_vector": int(len(frame) - features.nunique()),
        "unique_sessions": int(frame["session_id"].nunique()),
        "split_rows": frame[SPLIT_COLUMN].value_counts().sort_index().astype(int).to_dict(),
        "counts_by_split_dataset_status_family": counts.to_dict(orient="records"),
    }
