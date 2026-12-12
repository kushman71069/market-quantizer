from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class OHLCVBatch:
    timestamps_ns: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    features: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.timestamps_ns = np.asarray(self.timestamps_ns, dtype=np.int64)
        self.open = np.asarray(self.open, dtype=np.float64)
        self.high = np.asarray(self.high, dtype=np.float64)
        self.low = np.asarray(self.low, dtype=np.float64)
        self.close = np.asarray(self.close, dtype=np.float64)
        self.volume = np.asarray(self.volume, dtype=np.float64)
        if self.features is not None:
            self.features = np.asarray(self.features, dtype=np.float64)

        n = len(self.timestamps_ns)
        for name, arr in (
            ("open", self.open),
            ("high", self.high),
            ("low", self.low),
            ("close", self.close),
            ("volume", self.volume),
        ):
            if len(arr) != n:
                raise ValueError(f"Length mismatch on '{name}': {len(arr)} != {n}")
        if self.features is not None and len(self.features) != n:
            raise ValueError(f"Length mismatch on 'features': {len(self.features)} != {n}")

    def __len__(self) -> int:
        return len(self.timestamps_ns)

    def mask(self, keep: np.ndarray) -> "OHLCVBatch":
        return OHLCVBatch(
            timestamps_ns=self.timestamps_ns[keep],
            open=self.open[keep],
            high=self.high[keep],
            low=self.low[keep],
            close=self.close[keep],
            volume=self.volume[keep],
            features=self.features[keep] if self.features is not None else None,
        )

    def price_matrix(self) -> np.ndarray:
        return np.column_stack((self.open, self.high, self.low, self.close))

@dataclass
class ScrubReport:
    initial_rows: int
    final_rows: int
    steps: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        removed = self.initial_rows - self.final_rows
        detail = ", ".join(f"{k}={v}" for k, v in self.steps.items()) or "none"
        return f"Scrubbed {self.initial_rows:,} -> {self.final_rows:,} bars (removed {removed:,}; {detail})"

def drop_invalid_values(batch: OHLCVBatch) -> tuple[OHLCVBatch, int]:
    finite = (
        np.isfinite(batch.open) & np.isfinite(batch.high)
        & np.isfinite(batch.low) & np.isfinite(batch.close) & np.isfinite(batch.volume)
    )
    positive = (
        (batch.open > 0.0) & (batch.high > 0.0)
        & (batch.low > 0.0) & (batch.close > 0.0) & (batch.volume >= 0.0)
    )
    keep = finite & positive
    return batch.mask(keep), int(len(batch) - np.count_nonzero(keep))

def drop_zero_volume(batch: OHLCVBatch) -> tuple[OHLCVBatch, int]:
    keep = batch.volume > 0.0
    return batch.mask(keep), int(len(batch) - np.count_nonzero(keep))

def deduplicate_timestamps(batch: OHLCVBatch) -> tuple[OHLCVBatch, int]:
    if len(batch) == 0:
        return batch, 0
    order = np.argsort(batch.timestamps_ns, kind="mergesort")
    ts_sorted = batch.timestamps_ns[order]
    keep_sorted = np.empty(len(ts_sorted), dtype=bool)
    keep_sorted[:-1] = ts_sorted[:-1] != ts_sorted[1:]
    keep_sorted[-1] = True
    final_idx = order[keep_sorted]
    return batch.mask(final_idx), int(len(batch) - len(final_idx))

def repair_ohlc_bounds(batch: OHLCVBatch) -> tuple[OHLCVBatch, int]:
    if len(batch) == 0:
        return batch, 0
    # Swap inverted high/low first so low <= high is guaranteed before body clamping
    true_high = np.maximum(batch.high, batch.low)
    true_low = np.minimum(batch.high, batch.low)
    body_max = np.maximum(batch.open, batch.close)
    body_min = np.minimum(batch.open, batch.close)
    fixed_high = np.maximum(true_high, body_max)
    fixed_low = np.minimum(true_low, body_min)
    repaired = int(np.count_nonzero((fixed_high != batch.high) | (fixed_low != batch.low)))
    return (
        OHLCVBatch(
            timestamps_ns=batch.timestamps_ns,
            open=batch.open,
            high=fixed_high,
            low=fixed_low,
            close=batch.close,
            volume=batch.volume,
            features=batch.features,
        ),
        repaired,
    )

def filter_flash_spikes(batch: OHLCVBatch, max_jump_pct: float = 0.25) -> tuple[OHLCVBatch, int]:
    n = len(batch)
    if n < 3:
        return batch, 0
    c = batch.close
    prev_jump = np.abs(c[1:-1] - c[:-2]) / np.maximum(c[:-2], 1e-9)
    next_jump = np.abs(c[1:-1] - c[2:]) / np.maximum(c[2:], 1e-9)
    bridge_diff = np.abs(c[2:] - c[:-2]) / np.maximum(c[:-2], 1e-9)
    is_spike = (prev_jump > max_jump_pct) & (next_jump > max_jump_pct) & (bridge_diff < (max_jump_pct * 0.5))
    keep = np.ones(n, dtype=bool)
    keep[1:-1] = ~is_spike
    return batch.mask(keep), int(np.count_nonzero(is_spike))

def run_scrub_pipeline(
    batch: OHLCVBatch,
    remove_zero_volume: bool = True,
    max_jump_pct: float | None = 0.25,
) -> tuple[OHLCVBatch, ScrubReport]:
    initial = len(batch)
    steps: dict[str, int] = {}
    batch, steps["dropped_invalid"] = drop_invalid_values(batch)
    batch, steps["dropped_duplicates"] = deduplicate_timestamps(batch)
    if remove_zero_volume:
        batch, steps["dropped_zero_vol"] = drop_zero_volume(batch)
    if max_jump_pct is not None and max_jump_pct > 0.0:
        batch, steps["dropped_spikes"] = filter_flash_spikes(batch, max_jump_pct=max_jump_pct)
    batch, steps["repaired_wicks"] = repair_ohlc_bounds(batch)
    return batch, ScrubReport(initial_rows=initial, final_rows=len(batch), steps=steps)
