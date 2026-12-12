# Archived excerpt. For active implementations, see docs/ACTIVE_CODE_MAP.md.
"""
Code Excerpt: Ingestion & Columnar Projection
Source: src/preprocessing/ingestion.py
"""

from pathlib import Path
from typing import List, Optional, Union
import pandas as pd
import pyarrow.parquet as pq

def load_dataset(
    path: Union[str, Path],
    columns: Optional[List[str]] = None,
    use_pyarrow: bool = True,
) -> pd.DataFrame:
    """
    High-throughput columnar dataset loader with PyArrow acceleration.
    Enforces selective column projection to reduce peak resident memory.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.suffix == ".parquet":
        if use_pyarrow:
            table = pq.read_table(str(path), columns=columns)
            return table.to_pandas()
        return pd.read_parquet(path, columns=columns)
    elif path.suffix == ".csv":
        return pd.read_csv(path, usecols=columns)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")
