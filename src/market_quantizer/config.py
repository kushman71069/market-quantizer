from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

PriceDType = Literal["int32", "float32", "float64"]
FeatureDType = Literal["float32", "float16"]
VolumeDType = Literal["uint32", "uint64", "float32"]

@dataclass(frozen=True)
class QuantConfig:
    price_scale: int | Literal["auto"] = 10_000
    price_dtype: PriceDType = "int32"
    feature_dtype: FeatureDType = "float32"
    volume_dtype: VolumeDType = "uint32"
    drop_zero_volume: bool = True
    max_tick_jump_pct: float | None = 0.25
    keep_raw_prices: bool = False

    def __post_init__(self) -> None:
        if self.price_scale != "auto" and int(self.price_scale) <= 0:
            raise ValueError("price_scale must be 'auto' or a positive integer.")
        if self.max_tick_jump_pct is not None and self.max_tick_jump_pct <= 0:
            raise ValueError("max_tick_jump_pct must be positive or None.")
