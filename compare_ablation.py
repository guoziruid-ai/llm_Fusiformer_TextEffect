#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compare completed text-effect runs")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", default="./ablation_comparison.csv")
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        run_path = Path(run)
        metrics_path = run_path / "test_metrics.json"
        if not metrics_path.is_file():
            print(f"[SKIP] Missing {metrics_path}")
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append({
            "run": run_path.name,
            "mode": metrics.get("mode", ""),
            "best_epoch": metrics.get("best_epoch", ""),
            "best_val_mae": metrics.get("best_val_mae", ""),
            "test_mae": metrics.get("mae", ""),
            "test_rmse": metrics.get("rmse", ""),
            "test_mse": metrics.get("mse", ""),
            "n_test": metrics.get("n_test", ""),
        })

    if not rows:
        raise SystemExit("No test_metrics.json files found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved comparison: {output.resolve()}")
    for row in rows:
        print(f"{row['mode']:16s} | MAE={float(row['test_mae']):.6f} | RMSE={float(row['test_rmse']):.6f}")


if __name__ == "__main__":
    main()
