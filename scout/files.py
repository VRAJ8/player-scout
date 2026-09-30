"""Writing the files the API watches, so it never reads half of one."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write to a hidden temp file beside `path`, then rename it into place.

    The rename is atomic on one filesystem: the API's reload sees the old
    file or the new one, never a partial write. The temp name doesn't end in
    .parquet, so the API's file globs never pick it up.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
