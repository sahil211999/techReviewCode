#!/usr/bin/env python3
"""Scan results/*.json and write a markdown comparison table."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List


def load_metrics(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Skip files that are not results dicts (e.g. personas_sample.json is a list)
    if not isinstance(data, dict):
        return {}
    return data.get("metrics") or {}


def fmt(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out", default="results/summary.md")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.results_dir, "*.json")))
    rows: List[Dict[str, Any]] = []
    for path in paths:
        try:
            m = load_metrics(path)
        except (OSError, json.JSONDecodeError):
            continue
        cfg = m.get("config") or {}
        rows.append(
            {
                "file": os.path.basename(path),
                "method": cfg.get("method", ""),
                "model": cfg.get("model", ""),
                "neighbor_topk": cfg.get("neighbor_topk", ""),
                "item_topk": cfg.get("item_topk", cfg.get("max_items", "")),
                "n": m.get("n", ""),
                "accuracy": m.get("accuracy"),
                "MAE": m.get("MAE"),
                "RMSE": m.get("RMSE"),
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    lines = [
        "# Results summary",
        "",
        "| file | method | model | neighbor_topk | top_k / max_items | n | accuracy | MAE | RMSE |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            "| {file} | {method} | {model} | {neighbor_topk} | {item_topk} | {n} | {acc} | {mae} | {rmse} |".format(
                file=r["file"],
                method=r["method"],
                model=r["model"],
                neighbor_topk=r["neighbor_topk"],
                item_topk=r["item_topk"],
                n=r["n"],
                acc=fmt(r["accuracy"]),
                mae=fmt(r["MAE"]),
                rmse=fmt(r["RMSE"]),
            )
        )
    lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[aggregate] wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
