from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from .codecs import CodecMetadata, decode_prices, encode_features, encode_prices, pack_npz_bundle
from .config import QuantConfig
from .scrubbers import OHLCVBatch, ScrubReport, run_scrub_pipeline

@dataclass
class QuantizedBundle:
    timestamps_ns: np.ndarray
    prices: np.ndarray
    volume: np.ndarray
    features: np.ndarray | None
    meta: CodecMetadata
    scrub_report: ScrubReport
    raw_prices: np.ndarray | None = None

    def decode_prices(self) -> np.ndarray:
        return decode_prices(self.prices, scale=self.meta.price_scale)

    def to_npz(self, path: str) -> None:
        pack_npz_bundle(path, self.timestamps_ns, self.prices, self.volume, self.features, self.meta)

    def to_parquet(self, path: str, compression: str = "zstd") -> None:
        """Export quantized columns to ZSTD Parquet with embedded CodecMetadata."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("pyarrow is required for Parquet export: pip install pyarrow") from exc

        cols: dict[str, Any] = {
            "timestamp_ns": self.timestamps_ns,
            "open": self.prices[:, 0],
            "high": self.prices[:, 1],
            "low": self.prices[:, 2],
            "close": self.prices[:, 3],
            "volume": self.volume,
        }
        if self.features is not None:
            for i, name in enumerate(self.meta.feature_columns):
                cols[name] = self.features[:, i] if self.features.ndim > 1 else self.features

        table = pa.table(cols)
        existing_meta = table.schema.metadata or {}
        merged_meta = {**existing_meta, b"market_quantizer_meta": self.meta.to_json().encode("utf-8")}
        table = table.replace_schema_metadata(merged_meta)
        pq.write_table(table, path, compression=compression)

class MarketQuantizer:
    def __init__(self, config: QuantConfig | None = None) -> None:
        self.config = config or QuantConfig()

    def fit_transform(self, batch: OHLCVBatch, feature_names: list[str] | None = None) -> QuantizedBundle:
        clean_batch, report = run_scrub_pipeline(
            batch,
            remove_zero_volume=self.config.drop_zero_volume,
            max_jump_pct=self.config.max_tick_jump_pct,
        )
        raw_matrix = clean_batch.price_matrix()
        q_prices, resolved_scale = encode_prices(
            raw_matrix, dtype=self.config.price_dtype, scale=self.config.price_scale
        )
        if self.config.volume_dtype == "uint32":
            if clean_batch.volume.size > 0 and np.max(clean_batch.volume) > np.iinfo(np.uint32).max:
                raise OverflowError("Volume exceeds uint32 max; use volume_dtype='uint64'.")
            q_vol = clean_batch.volume.astype(np.uint32)
        elif self.config.volume_dtype == "uint64":
            q_vol = clean_batch.volume.astype(np.uint64)
        else:
            q_vol = clean_batch.volume.astype(np.float32)

        q_feat = None
        f_cols: list[str] = []
        if clean_batch.features is not None:
            q_feat = encode_features(clean_batch.features, dtype=self.config.feature_dtype)
            n_cols = q_feat.shape[1] if q_feat.ndim > 1 else 1
            f_cols = feature_names or [f"feat_{i}" for i in range(n_cols)]

        meta = CodecMetadata(
            price_dtype=self.config.price_dtype,
            price_scale=resolved_scale,
            feature_dtype=self.config.feature_dtype,
            price_columns=["open", "high", "low", "close"],
            feature_columns=f_cols,
            row_count=len(clean_batch),
        )
        return QuantizedBundle(
            timestamps_ns=clean_batch.timestamps_ns,
            prices=q_prices,
            volume=q_vol,
            features=q_feat,
            meta=meta,
            scrub_report=report,
            raw_prices=raw_matrix if self.config.keep_raw_prices else None,
        )
