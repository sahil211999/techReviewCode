"""
Baseline: predict Amazon ratings from raw user history with NO persona structure.

This is the control condition that Persona-DB needs to beat. Same target, same
model, same number of retrieved items (by embedding similarity), but no
distillation / induction / caching — just the raw review text.

Usage:
    python amazon/predict_baseline.py \
        --users data/Amazon/users.json \
        --model gpt-5.2 \
        --item_topk 5 \
        --out results/amazon_baseline_gpt52.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from adapters.llm_api import chatbot  # noqa: E402


PROMPT = """Predict this user's 1-5 rating for the target product, based on their past reviews.

PAST REVIEWS
{past}

TARGET PRODUCT
Title: {target_title}

Output ONLY a single integer 1-5 on the last line.

Rating:"""


# Turn a baseline model response into a 1-5 rating when possible.
def parse_rating(text: str) -> Optional[int]:
    if not text:
        return None
    for line in reversed(text.strip().splitlines()):
        for tok in reversed(line.replace(",", " ").split()):
            try:
                v = int(tok.strip(".,"))
                if 1 <= v <= 5:
                    return v
            except ValueError:
                continue
    return None


# Run the raw-history baseline and write its metrics.
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--users", required=True)
    p.add_argument("--model", default="gpt-5.2")
    p.add_argument("--item_topk", type=int, default=5)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    with open(args.users) as f:
        users = json.load(f)
    if args.limit > 0:
        users = users[:args.limit]

    # embed all history items + targets in one batch per user (cheap)
    rows = []
    correct = errs = 0
    abs_err = sq_err = 0.0

    for i, user in enumerate(users):
        hist = user["history"]
        target_title = user["target"]["title"] or user["target"]["item_id"]

        # retrieve top-k by similarity
        if args.item_topk > 0 and hist:
            texts = [f"{h['title']} {h['text']}"[:500] for h in hist]
            embs = np.asarray(chatbot(texts + [target_title],
                                      model="text-embedding-3-small"),
                              dtype=np.float32)
            hist_embs, tgt_emb = embs[:-1], embs[-1]
            sims = hist_embs @ tgt_emb / (
                (np.linalg.norm(hist_embs, axis=1) * np.linalg.norm(tgt_emb) + 1e-9)
            )
            top_idx = np.argsort(-sims)[:args.item_topk]
            picked = [hist[j] for j in top_idx]
        else:
            picked = hist[-args.item_topk:] if args.item_topk > 0 else hist

        past_lines = [
            f"- [{h['rating']}/5] {h['title'] or h['item_id']}: "
            f"{(h['text'] or '')[:200]}"
            for h in picked
        ] or ["(no history)"]

        prompt = PROMPT.format(past="\n".join(past_lines), target_title=target_title)
        resp = chatbot(prompt, model=args.model)
        pred = parse_rating(resp or "")
        gold = user["target"]["rating"]

        rows.append({"user_id": user["user_id"], "gold": gold, "pred": pred,
                     "prompt_chars": len(prompt)})
        if pred is None:
            errs += 1
        else:
            if pred == gold:
                correct += 1
            abs_err += abs(pred - gold)
            sq_err += (pred - gold) ** 2

        if (i + 1) % 10 == 0:
            n_ok = (i + 1) - errs
            print(f"[baseline {i+1}/{len(users)}] "
                  f"acc={correct/max(1,n_ok):.3f} MAE={abs_err/max(1,n_ok):.3f}")

    n_ok = len(rows) - errs
    metrics = {
        "n": len(rows),
        "n_parsed": n_ok,
        "parse_errors": errs,
        "accuracy": correct / n_ok if n_ok else 0.0,
        "MAE": abs_err / n_ok if n_ok else 0.0,
        "RMSE": math.sqrt(sq_err / n_ok) if n_ok else 0.0,
        "avg_prompt_chars": sum(r["prompt_chars"] for r in rows) / len(rows) if rows else 0,
        "config": {"model": args.model, "item_topk": args.item_topk, "method": "baseline"},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"metrics": metrics, "rows": rows}, f, indent=2)
    print(f"[done] {metrics}")


if __name__ == "__main__":
    main()