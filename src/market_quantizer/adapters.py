from __future__ import annotations
from typing import Any
import numpy as np
from .scrubbers import OHLCVBatch

def _to_utc_ns(timestamps: Any) -> np.ndarray:
    """Convert datetime-like array, Pandas Series/Index, strings, or epoch ints to int64 UTC nanoseconds."""
    if hasattr(timestamps, "tz") and timestamps.tz is not None:
        return timestamps.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    if hasattr(timestamps, "dt") and getattr(timestamps.dt, "tz", None) is not None:
        return timestamps.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)

    arr = timestamps.to_numpy() if hasattr(timestamps, "to_numpy") else np.asarray(timestamps)

    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]").astype(np.int64)

    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64)

    try:
        import pandas as pd
        parsed = pd.to_datetime(arr, utc=True).tz_localize(None)
        return parsed.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    except ImportError:
        return np.array(
            [np.datetime64(str(t).replace("Z", "").split("+")[0], "ns").astype(np.int64) for t in arr],
            dtype=np.int64,
        )

def from_dataframe(
    df: Any,
    symbol: str | None = None,
    feature_cols: list[str] | None = None,
    timestamp_col: str = "timestamp",
) -> OHLCVBatch:
    """Adapt a Pandas DataFrame or Alpaca BarSet.df into a canonical OHLCVBatch."""
    frame = df.df if hasattr(df, "df") else df

    if hasattr(frame.index, "names") and len(frame.index.names) > 1:
        frame = frame.reset_index()
    elif frame.index.name in ("timestamp", "time", "date"):
        frame = frame.reset_index()

    if "symbol" in frame.columns:
        symbols = frame["symbol"].unique()
        if symbol is not None:
            frame = frame[frame["symbol"] == symbol]
        elif len(symbols) > 1:
            raise ValueError(
                f"Multi-symbol DataFrame detected ({list(symbols)}). Pass `symbol='...'`."
            )

    ts_source = frame[timestamp_col] if timestamp_col in frame.columns else frame.index
    timestamps_ns = _to_utc_ns(ts_source)

    features = None
    if feature_cols:
        features = frame[feature_cols].to_numpy(dtype=np.float64)

    return OHLCVBatch(
        timestamps_ns=timestamps_ns,
        open=frame["open"].to_numpy(dtype=np.float64),
        high=frame["high"].to_numpy(dtype=np.float64),
        low=frame["low"].to_numpy(dtype=np.float64),
        close=frame["close"].to_numpy(dtype=np.float64),
        volume=frame["volume"].to_numpy(dtype=np.float64),
        features=features,
    )
