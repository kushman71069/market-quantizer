import numpy as np
import pytest
from market_quantizer import MarketQuantizer, OHLCVBatch, QuantConfig
from market_quantizer.codecs import decode_prices, encode_features, encode_prices, infer_safe_scale

def test_auto_scale_and_overflow() -> None:
    # Mid-cap prices -> scale 10,000
    assert infer_safe_scale(np.array([150.25, 420.99])) == 10_000
    # High-priced asset (e.g., BRK.A at $700,000) -> steps down to 1,000 to avoid int32 overflow
    assert infer_safe_scale(np.array([700_000.0])) == 1_000

    # Explicit scale=10_000 on $300,000 overflows int32 (3e9 > 2.14e9)
    with pytest.raises(OverflowError):
        encode_prices(np.array([[300_000.0]]), dtype="int32", scale=10_000)

def test_roundtrip_and_volume_overflow() -> None:
    prices = np.array([[45.1234, 45.5000, 45.0001, 45.2500]], dtype=np.float64)
    enc, scale = encode_prices(prices, dtype="int32", scale=10_000)
    assert enc.dtype == np.int32
    assert np.allclose(decode_prices(enc, scale), prices, atol=1e-12)

    # Float16 feature clipping
    f16 = encode_features(np.array([[1.5, 100_000.0]]), dtype="float16")
    assert f16.dtype == np.float16
    assert np.isfinite(f16).all()

    # Volume > uint32 max raises OverflowError unless uint64 is selected
    batch = OHLCVBatch(
        timestamps_ns=np.array([1_000_000_000], dtype=np.int64),
        open=np.array([10.0]),
        high=np.array([11.0]),
        low=np.array([9.0]),
        close=np.array([10.5]),
        volume=np.array([5_000_000_000.0]),
    )
    with pytest.raises(OverflowError):
        MarketQuantizer(QuantConfig(volume_dtype="uint32")).fit_transform(batch)

    bundle_u64 = MarketQuantizer(QuantConfig(volume_dtype="uint64")).fit_transform(batch)
    assert bundle_u64.volume.dtype == np.uint64
