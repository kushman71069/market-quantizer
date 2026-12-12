from __future__ import annotations
import argparse
from .codecs import unpack_npz_bundle

def main() -> None:
    parser = argparse.ArgumentParser(prog="market-quantize", description="Market data quantizer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    inspect_p = sub.add_parser("inspect", help="Inspect a quantized .npz bundle")
    inspect_p.add_argument("path", help="Path to .npz bundle")

    args = parser.parse_args()
    if args.cmd == "inspect":
        data = unpack_npz_bundle(args.path)
        meta = data["meta"]
        print(f"Rows       : {meta.row_count:,}")
        print(f"Price Dtype: {meta.price_dtype} (scale={meta.price_scale:,})")
        print(f"Feat Dtype : {meta.feature_dtype} ({len(meta.feature_columns)} cols)")

if __name__ == "__main__":
    main()
