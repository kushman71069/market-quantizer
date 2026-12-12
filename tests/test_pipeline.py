import os
import tempfile
import time
import numpy as np
from market_quantizer import MarketQuantizer, OHLCVBatch, QuantConfig
from market_quantizer.codecs import decode_base64_blob, encode_base64_blob, unpack_npz_bundle

def generate_synthetic_bars(n_bars: int = 500_000, seed: int = 42) -> OHLCVBatch:
    rng = np.random.default_rng(seed)
    start_ns = 1_704_119_400_000_000_000
    timestamps_ns = start_ns + np.arange(n_bars, dtype=np.int64) * 60_000_000_000
    returns = rng.normal(0.0, 0.0012, size=n_bars)
    close = np.round(45.0 * np.exp(np.cumsum(returns)), 4)
    open_ = np.roll(close, 1)
    open_[0] = 45.0
    spread = np.round(np.abs(rng.normal(0.0, 0.04, size=n_bars)), 4)
    high = np.round(np.maximum(open_, close) + spread, 4)
    low = np.round(np.maximum(0.01, np.minimum(open_, close) - spread), 4)
    volume = rng.integers(100, 250_000, size=n_bars).astype(np.float64)

    # Dirty exchange prints
    volume[100:150] = 0.0
    high[500:525] = low[500:525] - 0.05
    close[10_000] = close[9_999] * 2.50
    timestamps_ns[20_000] = timestamps_ns[19_999]

    features_f64 = rng.normal(0.0, 1.0, size=(n_bars, 10)).astype(np.float64)
    return OHLCVBatch(timestamps_ns, open_, high, low, close, volume, features=features_f64)

def test_500k_roundtrip() -> None:
    raw = generate_synthetic_bars(500_000)
    t0 = time.perf_counter()
    cfg = QuantConfig(price_scale="auto", keep_raw_prices=True)
    bundle = MarketQuantizer(cfg).fit_transform(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify feature alignment matches scrubbed row count
    assert bundle.features is not None
    assert len(bundle.features) == len(bundle.prices) == bundle.meta.row_count

    # Verify exact fixed-point price round-trip against aligned raw prices
    decoded = bundle.decode_prices()
    assert bundle.raw_prices is not None
    assert np.all(decoded[:, 2] <= decoded[:, 1]), "Inverted low > high remained!"
    max_err = float(np.max(np.abs(decoded - bundle.raw_prices)))
    assert max_err < 1e-9

    # Verify Base64 slice round-trip
    blob = encode_base64_blob(bundle.prices[:1_000])
    assert np.array_equal(bundle.prices[:1_000], decode_base64_blob(blob))

    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "q500k.npz")
        bundle.to_npz(out_path)
        loaded = unpack_npz_bundle(out_path)
        assert loaded["meta"].price_scale == bundle.meta.price_scale
        disk_mb = os.path.getsize(out_path) / (1024 ** 2)

    print(f"\n{bundle.scrub_report.summary()}")
    print(f"Runtime: {elapsed_ms:.2f} ms | .npz disk: {disk_mb:.2f} MB")

if __name__ == "__main__":
    test_500k_roundtrip()
