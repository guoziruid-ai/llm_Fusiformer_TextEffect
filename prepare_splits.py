#!/usr/bin/env python3
import argparse
from data.split_utils import make_split_manifest, save_split_manifest


def main():
    parser = argparse.ArgumentParser(description="Create a fixed, ID-based JARVIS split manifest")
    parser.add_argument("--data", required=True, help="JARVIS JSON array")
    parser.add_argument("--target", default="e_form")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--output", default="./splits/jarvis_eform_seed42.json")
    args = parser.parse_args()

    manifest = make_split_manifest(
        args.data, target=args.target, seed=args.seed,
        ratios=tuple(args.ratios), require_description=True,
    )
    path = save_split_manifest(manifest, args.output)
    print(f"Split manifest: {path}")
    print(f"Raw records: {manifest['raw_count']}")
    print(f"Valid records: {manifest['valid_count']}")
    print(f"Train/Val/Test: {len(manifest['train_ids'])}/"
          f"{len(manifest['val_ids'])}/{len(manifest['test_ids'])}")
    print(f"Filtered: {manifest['filtered_counts']}")
    print(f"SHA256: {manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
