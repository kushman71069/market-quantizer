# market-quantizer

**Author:** Matt  
**License:** MIT

A fast, lightweight Python pipeline for scrubbing dirty exchange prints and quantizing historical OHLCV + feature datasets for backtesting.

## Why Fixed-Point `int32` + Downcast Features?
* **Zero Execution Price Drift:** Storing `open`, `high`, `low`, and `close` as scaled `int32` (`scale=10,000` -> `$0.0001` resolution) cuts price memory in half (`float64` -> `int32`) while preserving exact cent/sub-penny prices for limit and stop order fills.
* **Compact Feature Tensors:** Derived technical indicators and model features downcast cleanly to `float32` or `float16` with `inf` boundary protection.
* **Aligned Hygiene Pipeline:** Drops NaNs/Infs, deduplicates timestamps, removes zero-volume prints, filters flash spikes, and repairs inverted `low > high` wicks while keeping feature matrices strictly row-aligned.

## Installation

```bash
pip install git+https://https://github.com/market-quantizer.git
# Or locally in editable mode:
pip install -e .
```

## Quickstart

```python
from market_quantizer import MarketQuantizer, QuantConfig, from_dataframe

batch = from_dataframe(bars_df, symbol="AAPL", feature_cols=["vwap", "rvol_20"])
bundle = MarketQuantizer(QuantConfig(price_scale="auto")).fit_transform(batch)

print(bundle.scrub_report.summary())
bundle.to_npz("aapl_quantized.npz")
```

## Benchmarks

| Dataset | Raw `float64` RAM | Quantized RAM (`int32` + `uint32`) | Compressed `.npz` Disk | Scrub + Quantize Time |
| :--- | :---: | :---: | :---: | :---: |
| **Synthetic Dirty Bars (499,948 bars, 10 features)** | 61.03 MB | 34.33 MB | 24.86 MB | 248.6 ms |
| **Multi-Ticker 15m Equity Dataset (33 symbols, 1,458,391 bars)** | 66.76 MB | 38.94 MB | 21.16 MB | 190.5 ms |
