"""Load the canonical Parquet dataset."""

from pathlib import Path

import pandas as pd

from .schema import CANONICAL_COLUMNS, validate_columns


def load_canonical(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Canonical dataset not found: {path}")
    frame = pd.read_parquet(path)
    validate_columns(list(frame.columns))
    if frame.empty:
        raise ValueError("Canonical dataset is empty")
    return frame
