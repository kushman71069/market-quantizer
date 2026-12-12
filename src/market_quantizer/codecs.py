from __future__ import annotations
import base64
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal
import numpy as np
from .config import FeatureDType, PriceDType

INT32_MAX = np.iinfo(np.int32).max
INT32_MIN = np.iinfo(np.int32).min

@dataclass(frozen=True)
class CodecMetadata:
    price_dtype: PriceDType
    price_scale: int
    feature_dtype: FeatureDType
    price_columns: list[str]
    feature_columns: list[str]
    row_count: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "CodecMetadata":
        return cls(**json.loads(raw))

def infer_safe_scale(values: np.ndarray, preferred_scale: int = 10_000, min_scale: int = 100) -> int:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return preferred_scale
    peak = float(np.max(np.abs(finite)))
    if peak == 0.0:
        return preferred_scale
    scale = preferred_scale
    while scale >= min_scale:
        if peak * scale < (INT32_MAX * 0.95):
            return scale
        scale //= 10
    raise OverflowError(f"Peak value {peak} exceeds safe int32 range at scale={min_scale}.")

def encode_prices(prices: np.ndarray, dtype: PriceDType = "int32", scale: int | Literal["auto"] = 10_000) -> tuple[np.ndarray, int]:
    arr = np.asarray(prices, dtype=np.float64)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Prices contain NaN or Inf. Run scrubbers before encoding.")
    if dtype == "float64":
        return arr.astype(np.float64, copy=False), 1
    if dtype == "float32":
        return arr.astype(np.float32), 1
    if dtype == "int32":
        resolved_scale = infer_safe_scale(arr) if scale == "auto" else int(scale)
        if resolved_scale <= 0:
            raise ValueError(f"price_scale must be positive, got {resolved_scale}.")
        scaled = np.rint(arr * resolved_scale)
        if np.any(scaled > INT32_MAX) or np.any(scaled < INT32_MIN):
            raise OverflowError(f"Scaled prices overflow int32 at scale={resolved_scale}.")
        return scaled.astype(np.int32), resolved_scale
    raise ValueError(f"Unsupported price dtype: {dtype}")

def decode_prices(encoded: np.ndarray, scale: int = 10_000) -> np.ndarray:
    arr = np.asarray(encoded)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / float(scale)
    return arr.astype(np.float64)

def encode_features(features: np.ndarray, dtype: FeatureDType = "float32", clip_inf: bool = True) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    target = np.float32 if dtype == "float32" else np.float16
    info = np.finfo(target)
    if clip_inf:
        arr = np.clip(arr, float(info.min), float(info.max))
    return arr.astype(target)

def pack_npz_bundle(path: str, timestamps_ns: np.ndarray, prices: np.ndarray, volume: np.ndarray, features: np.ndarray | None, meta: CodecMetadata) -> None:
    payload: dict[str, Any] = {
        "timestamps_ns": np.asarray(timestamps_ns, dtype=np.int64),
        "prices": prices,
        "volume": volume,
        "meta_json": np.array(meta.to_json()),
    }
    if features is not None:
        payload["features"] = features
    np.savez_compressed(path, **payload)

def unpack_npz_bundle(path: str) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        meta = CodecMetadata.from_json(str(archive["meta_json"].item()))
        out: dict[str, Any] = {
            "timestamps_ns": archive["timestamps_ns"],
            "prices": archive["prices"],
            "volume": archive["volume"],
            "meta": meta,
        }
        if "features" in archive:
            out["features"] = archive["features"]
    return out

def encode_base64_blob(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    header = json.dumps({"dtype": str(contig.dtype), "shape": list(contig.shape)}).encode("utf-8")
    raw = len(header).to_bytes(4, byteorder="little") + header + contig.tobytes()
    return base64.b64encode(raw).decode("ascii")

def decode_base64_blob(blob: str) -> np.ndarray:
    raw = base64.b64decode(blob.encode("ascii"))
    header_len = int.from_bytes(raw[:4], byteorder="little")
    header = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
    arr = np.frombuffer(raw[4 + header_len :], dtype=np.dtype(header["dtype"]))
    return arr.reshape(header["shape"]).copy()
