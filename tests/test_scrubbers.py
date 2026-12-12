import numpy as np
from market_quantizer.scrubbers import OHLCVBatch, run_scrub_pipeline

def test_scrub_edge_cases() -> None:
    ts = np.array([100, 200, 200, 300, 400, 500, 600], dtype=np.int64)
    o = np.array([10.0, 10.1, 10.2, 10.3, 10.4, 50.0, 10.5])
    # Bar 4 (ts=400) has an inverted wick: low (10.8) > high (10.2)
    h = np.array([10.5, 10.5, 10.6, 10.7, 10.2, 55.0, 10.8])
    l = np.array([9.9, 10.0, 10.1, 10.2, 10.8, 49.0, 10.2])
    c = np.array([10.1, 10.2, 10.3, 10.4, 10.3, 52.0, 10.4])  # Bar 5 (52.0) is a flash spike
    v = np.array([1000.0, 500.0, 600.0, 0.0, 800.0, 900.0, 700.0])  # Bar 3 has 0 volume
    feats = np.arange(14, dtype=np.float64).reshape(7, 2)

    batch = OHLCVBatch(ts, o, h, l, c, v, features=feats)
    clean, report = run_scrub_pipeline(batch, remove_zero_volume=True, max_jump_pct=0.25)

    # Expected surviving timestamps: 100, 200 (latest print close=10.3), 400 (wick fixed), 600
    assert list(clean.timestamps_ns) == [100, 200, 400, 600]
    assert clean.close[1] == 10.3
    assert clean.low[2] <= clean.high[2]
    assert clean.features is not None and clean.features.shape == (4, 2)
    assert report.steps["dropped_duplicates"] == 1
    assert report.steps["dropped_zero_vol"] == 1
    assert report.steps["dropped_spikes"] == 1
    assert report.steps["repaired_wicks"] == 1
