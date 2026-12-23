#!/usr/bin/env python3
"""Summarize the MP 65,413-record frozen text ablation runs."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='Run directories containing test_metrics.json')
    p.add_argument('--output', required=True)
    args = p.parse_args()

    rows = []
    reference_ids = None
    reference_targets = None
    for run_arg in args.runs:
        run = Path(run_arg).expanduser().resolve()
        metrics_path = run / 'test_metrics.json'
        pred_path = run / 'test_predictions.csv'
        if not metrics_path.is_file() or not pred_path.is_file():
            raise FileNotFoundError(f'Missing test metrics/predictions under {run}')
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        with pred_path.open(newline='', encoding='utf-8') as f:
            predictions = list(csv.DictReader(f))
        ids = [row['mp_id'] for row in predictions]
        targets = [float(row['target']) for row in predictions]
        if reference_ids is None:
            reference_ids, reference_targets = ids, targets
        elif ids != reference_ids or targets != reference_targets:
            raise ValueError(
                f'Test sample IDs/order/targets differ in {run}; paired comparison is invalid.'
            )
        rows.append({
            'mode': metrics.get('mode', run.name),
            'run_directory': str(run),
            'n_test': metrics.get('n_test', len(predictions)),
            'mae': metrics.get('mae'),
            'rmse': metrics.get('rmse'),
            'mse': metrics.get('mse'),
            'best_epoch': metrics.get('best_epoch'),
            'best_val_mae': metrics.get('best_val_mae'),
            'graph_frozen_parameters': metrics.get('graph_frozen_parameters'),
            'text_adapter_trainable_parameters': metrics.get('text_adapter_trainable_parameters'),
            'regression_head_frozen': metrics.get('regression_head_frozen'),
        })

    graph_rows = [r for r in rows if r['mode'] == 'graph_only']
    graph_mae = float(graph_rows[0]['mae']) if graph_rows and graph_rows[0]['mae'] is not None else None
    for row in rows:
        mae = row['mae']
        row['mae_improvement_vs_graph_only_percent'] = (
            (graph_mae - float(mae)) / graph_mae * 100.0
            if graph_mae is not None and mae is not None and graph_mae != 0 else None
        )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'[SUCCESS] comparison: {output}')
    for row in rows:
        print(f"{row['mode']:>14} | MAE={row['mae']:.6f} | RMSE={row['rmse']:.6f} | n={row['n_test']}")
    print('[CHECK] all four groups use identical test IDs and target order.')


if __name__ == '__main__':
    main()
