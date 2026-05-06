"""
Amazon Reviews dataset adapter for Persona-DB.

Takes the standard Amazon Reviews 5-core JSON-lines format from McAuley et al.
and converts each user into the record shape Persona-DB's llm_predict.py expects.

USAGE
-----
    python amazon/prepare_amazon.py \
        --category Electronics_5.json.gz \
        --out_dir data/Amazon \
        --min_hist 10 --max_hist 50 \
        --n_users 200

INPUT FORMAT (one JSON object per line, gzipped):
    {
      "reviewerID": "A3SGXH7AUHU8GW",
      "asin": "B001E4KFG0",
      "reviewText": "Great product...",
      "overall": 5.0,
      "summary": "Five Stars",
      "unixReviewTime": 1393545600,
      ...
    }

OUTPUT FORMAT (data/Amazon/users.json):
    [
      {
        "user_id": "A3SGXH7AUHU8GW",
        "history": [
          {"item_id": "...", "title": "...", "text": "review text",
           "rating": 5, "timestamp": 1393545600},
          ...
        ],
        "target": {
          "item_id": "B001E4KFG0",
          "title": "...",
          "text": "...",       # held out for evaluation only
          "rating": 5           # the label we're predicting
        }
      },
      ...
    ]

The target is the user's MOST RECENT review; history is everything before it.
This gives us a proper train/test split per user.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Dict, List, Optional

# Publicly hosted Amazon Reviews subsets (McAuley lab mirror, 5-core).
# These URLs rotate occasionally; the script also accepts a local --category path.
MCAULEY_BASE = "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFiles"
# HuggingFace 2023 mirror (used as fallback when McAuley server is down).
HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories"
# Map 5-core filename -> HF 2023 JSONL filename
HF_FILENAME_MAP = {
    "Musical_Instruments_5.json.gz": "Musical_Instruments.jsonl",
    "Electronics_5.json.gz": "Electronics.jsonl",
    "Video_Games_5.json.gz": "Video_Games.jsonl",
}
DEFAULT_CATEGORIES = [
    "Electronics_5.json.gz",
    "Video_Games_5.json.gz",
    "Musical_Instruments_5.json.gz",
]


# Download a dataset file while retrying transient network failures.
def _download_to(url: str, dest: str, timeout_sec: float, retries: int) -> None:
    """Stream download with timeout and retries (urlretrieve has no timeout)."""
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            if os.path.exists(dest):
                os.remove(dest)
            req = urllib.request.Request(url, headers={"User-Agent": "persona-db-ext/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                chunk = 256 * 1024
                with open(dest, "wb") as out:
                    while True:
                        b = resp.read(chunk)
                        if not b:
                            break
                        out.write(b)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            print(f"[download] attempt {attempt + 1}/{retries} failed: {e}")
            time.sleep(3.0 * (attempt + 1))
    raise last_err  # type: ignore[misc]


# Resolve a local category file or fetch it into the cache.
def maybe_download(category: str, cache_dir: str) -> str:
    """If category is a local path, use it; else download to cache_dir.
    Falls back to HuggingFace 2023 mirror if McAuley server is unreachable.
    """
    if os.path.exists(category):
        return category
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, os.path.basename(category))
    if os.path.exists(dest):
        return dest
    timeout = float(os.environ.get("AMAZON_DOWNLOAD_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("AMAZON_DOWNLOAD_RETRIES", "4"))

    # Try McAuley server first
    primary_url = f"{MCAULEY_BASE}/{category}"
    print(f"[download] {primary_url} -> {dest} (timeout={timeout}s retries={retries})")
    try:
        _download_to(primary_url, dest, timeout_sec=30, retries=1)
        return dest
    except Exception as primary_err:
        print(f"[download] McAuley server failed ({primary_err}); trying HuggingFace mirror")

    # Fallback: HuggingFace 2023 - if that is not available 
    hf_filename = HF_FILENAME_MAP.get(os.path.basename(category))
    if hf_filename:
        hf_dest = os.path.join(cache_dir, hf_filename)
        if os.path.exists(hf_dest):
            return hf_dest
        hf_url = f"{HF_BASE}/{hf_filename}"
        print(f"[download] {hf_url} -> {hf_dest}")
        try:
            _download_to(hf_url, hf_dest, timeout_sec=timeout, retries=retries)
            return hf_dest
        except Exception as hf_err:
            if os.path.exists(hf_dest):
                try:
                    os.remove(hf_dest)
                except OSError:
                    pass
            raise RuntimeError(
                f"Could not download from McAuley server ({primary_err}) or "
                f"HuggingFace ({hf_err}).\n"
                f"Download manually from https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023 "
                f"and pass the local path with --category."
            )
    # No HF mapping — re-raise original error
    raise RuntimeError(
        f"Could not download {primary_url}: {primary_err}\n"
        f"No HuggingFace mirror available for '{category}'."
    )


# Load optional product titles so output records have readable item names.
def load_metadata(meta_path: Optional[str]) -> Dict[str, str]:
    """Optional: load item metadata (asin -> title) from a meta_*.json.gz file."""
    if not meta_path or not os.path.exists(meta_path):
        return {}
    print(f"[meta] loading titles from {meta_path}")
    titles: Dict[str, str] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rec.get("asin")
            title = rec.get("title") or rec.get("description") or ""
            if asin and title:
                titles[asin] = title[:200]  # truncate to keep prompts small
    return titles


# Convert newer Amazon review fields into the older 5-core shape.
def _normalize_record(rec: dict) -> dict:
    """Normalize 2023 HF field names to 2018 5-core field names."""
    if "reviewerID" not in rec and "user_id" in rec:
        rec["reviewerID"] = rec["user_id"]
    if "overall" not in rec and "rating" in rec:
        rec["overall"] = rec["rating"]
    if "reviewText" not in rec and "text" in rec:
        rec["reviewText"] = rec["text"]
    if "summary" not in rec and "title" in rec:
        rec["summary"] = rec["title"]
    # 2023 timestamps are in milliseconds; normalize to seconds
    if "unixReviewTime" not in rec and "timestamp" in rec:
        ts = rec["timestamp"]
        rec["unixReviewTime"] = int(ts) // 1000 if ts and int(ts) > 1e10 else int(ts or 0)
    return rec


# Read reviews from JSONL or gzipped JSONL into normalized records.
def load_reviews(path: str) -> List[dict]:
    print(f"[reviews] loading {path}")
    out = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec = _normalize_record(rec)
            if "reviewerID" not in rec or "asin" not in rec or "overall" not in rec:
                continue
            out.append(rec)
    print(f"[reviews] {len(out):,} reviews loaded")
    return out


# Collect each review under its reviewer and sort their timeline.
def group_by_user(reviews: List[dict]) -> Dict[str, List[dict]]:
    by_user: Dict[str, List[dict]] = defaultdict(list)
    for r in reviews:
        by_user[r["reviewerID"]].append(r)
    for uid in by_user:
        by_user[uid].sort(key=lambda r: r.get("unixReviewTime", 0))
    return by_user


# Turn qualifying user timelines into Persona-DB train/test records.
def build_records(
    by_user: Dict[str, List[dict]],
    titles: Dict[str, str],
    min_hist: int,
    max_hist: int,
    n_users: int,
    seed: int,
) -> List[dict]:
    """
    For each qualifying user:
      - sort reviews chronologically (already done)
      - hold out the most recent review as the target
      - use up to max_hist of the remaining reviews as history
      - skip users with fewer than min_hist+1 total reviews
    """
    random.seed(seed)
    eligible = [uid for uid, revs in by_user.items() if len(revs) >= min_hist + 1]
    print(f"[build] {len(eligible):,} users have >= {min_hist+1} reviews")

    random.shuffle(eligible)
    if n_users > 0:
        eligible = eligible[:n_users]

    records = []
    for uid in eligible:
        revs = by_user[uid]
        target = revs[-1]
        history = revs[:-1][-max_hist:]  # most recent max_hist before target

        hist_records = []
        for r in history:
            asin = r["asin"]
            hist_records.append({
                "item_id": asin,
                "title": titles.get(asin, ""),
                "text": (r.get("reviewText") or r.get("summary") or "")[:500],
                "rating": int(round(float(r["overall"]))),
                "timestamp": r.get("unixReviewTime", 0),
            })

        target_asin = target["asin"]
        target_record = {
            "item_id": target_asin,
            "title": titles.get(target_asin, ""),
            "text": (target.get("reviewText") or target.get("summary") or "")[:500],
            "rating": int(round(float(target["overall"]))),
            "timestamp": target.get("unixReviewTime", 0),
        }

        records.append({
            "user_id": uid,
            "history": hist_records,
            "target": target_record,
        })
    return records


# Write a small synthetic users file for offline or CI smoke runs.
def write_demo_users(
    out_dir: str,
    n_users: int,
    min_hist: int,
    max_hist: int,
    seed: int,
) -> str:
    """
    Synthetic users.json for offline runs when Amazon downloads are unavailable.
    Each user has min_hist..max_hist history items plus one held-out target.
    """
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "users.json")
    n_hist = max(min_hist, min(max_hist, min_hist + 5))
    records = []
    for u in range(n_users):
        uid = f"demo_user_{u:04d}"
        total = min(max_hist, n_hist + rng.randint(0, 5))
        # last review is target; rest is history
        all_items = []
        for j in range(total):
            rating = rng.randint(1, 5)
            all_items.append(
                {
                    "item_id": f"DEMO_{u}_{j:02d}",
                    "title": f"Demo Instrument {j % 4} (series {u % 3})",
                    "text": (
                        "Solid build and warm tone. Battery life is fine for practice. "
                        "Would recommend for beginners."
                        if j % 2 == 0
                        else "Harsh highs at max volume. Good value for the price."
                    ),
                    "rating": rating,
                    "timestamp": 1_700_000_000 + j * 3600 + u,
                }
            )
        target = all_items[-1]
        history = all_items[:-1]
        records.append({"user_id": uid, "history": history, "target": target})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"[demo] wrote {len(records)} synthetic users -> {out_path}")
    return out_path


# Parse CLI flags and prepare the Amazon users.json file.
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--demo",
        action="store_true",
        help="Skip download: write synthetic users.json to --out_dir (for offline / CI).",
    )
    p.add_argument("--category", default="",
                   help="Either an Amazon category filename like 'Electronics_5.json.gz' "
                        "(auto-downloaded) or a local path. Not used with --demo.")
    p.add_argument("--meta", default=None,
                   help="Optional meta_<Category>.json.gz for item titles.")
    p.add_argument("--cache_dir", default="data/Amazon/_cache")
    p.add_argument("--out_dir", default="data/Amazon")
    p.add_argument("--min_hist", type=int, default=10)
    p.add_argument("--max_hist", type=int, default=50)
    p.add_argument("--n_users", type=int, default=200,
                   help="0 = all eligible users")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.demo:
        write_demo_users(
            args.out_dir,
            n_users=max(1, args.n_users) if args.n_users > 0 else 8,
            min_hist=max(2, args.min_hist),
            max_hist=max(args.min_hist + 1, args.max_hist),
            seed=args.seed,
        )
        return

    if not args.category:
        p.error("--category is required unless --demo is set")

    reviews_path = maybe_download(args.category, args.cache_dir)
    titles = load_metadata(args.meta) if args.meta else {}

    reviews = load_reviews(reviews_path)
    by_user = group_by_user(reviews)
    records = build_records(
        by_user, titles,
        min_hist=args.min_hist,
        max_hist=args.max_hist,
        n_users=args.n_users,
        seed=args.seed,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "users.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"[done] wrote {len(records)} users to {out_path}")

    # Sanity: distribution of target ratings
    from collections import Counter
    dist = Counter(r["target"]["rating"] for r in records)
    print(f"[stats] target rating distribution: {dict(sorted(dist.items()))}")


if __name__ == "__main__":
    main()