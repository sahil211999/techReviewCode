"""
Persona-DB evaluation on Amazon Product Reviews.

Implements the three-layer hierarchical refinement from Sun et al. (2024) adapted
to the Amazon Reviews domain, then runs rating prediction on held-out target items.

Pipeline per user (HISTORY is the base; three LLM-generated layers on top):
    0. HISTORY       : raw review records (from prepare_amazon.py)
    1. DISTILLED     : per-review summaries (facets: what the user cared about)
    2. INDUCED       : abstracted traits inferred across reviews
                       (e.g. "price-sensitive", "prefers minimalist design")
    3. CACHE         : QA pairs anticipating rating-prediction questions

Prediction uses layers 1+2 (distilled summaries + induced traits).
Layer 3 (QA cache) is built and stored but not injected into the prediction prompt.

Prediction:
    - retrieve top-k items from history by title similarity (embeddings)
    - OPTIONALLY do collaborative retrieval: find users with similar INDUCED
      personas, borrow their top-k similar items as extra context
    - prompt the LLM with persona + retrieved items + target item
    - ask for a 1-5 rating

Metrics: accuracy (exact match), MAE (1-5 scale), RMSE.

USAGE
-----
    # Build persona DB once per (users_file, model) combo:
    python amazon/predict_amazon.py build \
        --users data/Amazon/users.json \
        --model gpt-5.2 \
        --out_db data/Amazon/personas_gpt52.json

    # Then run predictions (fast; just retrieval + 1 LLM call per user):
    python amazon/predict_amazon.py predict \
        --users data/Amazon/users.json \
        --db data/Amazon/personas_gpt52.json \
        --model gpt-5.2 \
        --item_topk 5 \
        --neighbor_topk 0 \
        --out results/amazon_gpt52.json

    # Collaborative mode: set --neighbor_topk 3 --item_topk_collab 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Path setup: assume this file lives in amazon/ next to adapters/llm_api.py
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from adapters.llm_api import chatbot  # noqa: E402


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
DISTILL_PROMPT = """You will summarize a single product review in 2-3 sentences,
focusing on what the reviewer valued, disliked, or expected from the product.
Do not repeat the rating; capture the *reasoning* instead.

Product: {title}
Rating: {rating}/5
Review: {text}

Summary:"""

INDUCE_PROMPT = """Below are short summaries of product reviews written by a single user.
Infer 3-5 abstract, reusable traits describing what this user tends to care about
when evaluating products. Traits should be short phrases, not sentences.

Summaries:
{summaries}

Respond with a JSON object of the form:
{{"traits": ["trait 1", "trait 2", ...]}}"""

CACHE_PROMPT = """Given this user's inferred traits and review history, generate 3
anticipatory Q&A pairs that could help predict their future product ratings.
Each question should probe a decision factor; each answer should be a short
evidence-backed claim.

Traits: {traits}
Review summaries:
{summaries}

Respond with a JSON object:
{{"qa": [{{"q": "...", "a": "..."}}, ...]}}"""

PREDICT_PROMPT = """You are predicting how a user will rate a new product on a 1-5 scale.

USER PERSONA
Traits: {traits}

Relevant past reviews (their own):
{own_items}
{collab_block}
TARGET PRODUCT
Title: {target_title}

Based on the user's persona and their past behavior on similar products,
predict the rating they will give this target product.

Your response must be a single digit: 1, 2, 3, 4, or 5. No words, no explanation, no punctuation. Just the digit.

Rating:"""

COLLAB_BLOCK_TEMPLATE = """
Relevant reviews from users with similar personas:
{collab_items}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# Pull usable JSON out of model responses that may include extra formatting.
def safe_json(text: str, fallback):
    """LLMs occasionally wrap JSON in prose or code fences; strip and parse."""
    if text is None:
        return fallback
    s = text.strip()
    if s.startswith("```"):
        # strip ```json ... ```
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.strip()
    # find first { and last }
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        return fallback
    try:
        return json.loads(s[i:j+1])
    except json.JSONDecodeError:
        return fallback


# Turn a model response into a clean 1-5 rating when possible.
def parse_rating(text: str) -> Optional[int]:
    """Extract a 1-5 integer from the model's response (look at last line first)."""
    if text is None:
        return None
    for line in reversed(text.strip().splitlines()):
        line = line.strip().rstrip(".").rstrip(",")
        # try pure int
        try:
            v = int(line)
            if 1 <= v <= 5:
                return v
        except ValueError:
            pass
        # try last token
        tokens = line.replace(",", " ").split()
        for tok in reversed(tokens):
            try:
                v = int(tok)
                if 1 <= v <= 5:
                    return v
            except ValueError:
                continue
    return None


# Measure how similar two embedding vectors are.
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# Ask the embedding model for vectors for a batch of strings.
def embed_texts(texts: List[str]) -> np.ndarray:
    """Batch embedding via the same chatbot() interface (list input -> embeddings)."""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32)
    vecs = chatbot(texts, model="text-embedding-3-small")
    if vecs is None:
        raise RuntimeError("Embedding call returned None")
    return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Step 1-3: Build hierarchical persona DB
# ---------------------------------------------------------------------------
# Summarize each review into the traits and preferences it reveals.
def distill_user(user: dict, model: str) -> List[str]:
    """Layer 2: per-review summaries."""
    summaries = []
    for h in user["history"]:
        prompt = DISTILL_PROMPT.format(
            title=h["title"] or h["item_id"],
            rating=h["rating"],
            text=h["text"] or "(no text)",
        )
        resp = chatbot(prompt, model=model)
        summaries.append((resp or "").strip())
    return summaries


# Generalize the review summaries into reusable persona traits.
def induce_user(summaries: List[str], model: str) -> List[str]:
    """Layer 3: abstracted traits inferred across reviews."""
    if not summaries:
        return []
    joined = "\n".join(f"- {s}" for s in summaries)
    prompt = INDUCE_PROMPT.format(summaries=joined)
    resp = chatbot(prompt, model=model, response_format="json_object")
    obj = safe_json(resp, {"traits": []})
    return [t.strip() for t in obj.get("traits", []) if isinstance(t, str)]


# Build small Q&A notes that can help future rating predictions.
def cache_user(summaries: List[str], traits: List[str], model: str) -> List[dict]:
    """Layer 4: anticipatory QA pairs."""
    if not summaries or not traits:
        return []
    prompt = CACHE_PROMPT.format(
        traits=", ".join(traits),
        summaries="\n".join(f"- {s}" for s in summaries[:20]),
    )
    resp = chatbot(prompt, model=model, response_format="json_object")
    obj = safe_json(resp, {"qa": []})
    return obj.get("qa", [])


# Create or resume the persona database for all requested users.
def build_persona_db(users_path: str, out_path: str, model: str, limit: int = 0):
    with open(users_path) as f:
        users = json.load(f)
    if limit > 0:
        users = users[:limit]

    # --- Resume support: load any existing checkpoint so crashes don't lose progress ---
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if os.path.exists(out_path):
        with open(out_path) as f:
            db = json.load(f)
        done_ids = {entry["user_id"] for entry in db}
        print(f"[resume] found {len(done_ids)} already-built users in {out_path}")
    else:
        db = []
        done_ids = set()

    t0 = time.time()
    for i, user in enumerate(users):
        uid = user["user_id"]
        if uid in done_ids:
            print(f"[skip {i+1}/{len(users)}] user={uid} already built")
            continue

        print(f"[build {i+1}/{len(users)}] user={uid}")
        summaries = distill_user(user, model)
        traits = induce_user(summaries, model)
        qa = cache_user(summaries, traits, model)

        # item titles for retrieval later (embed here too to save later cost)
        item_texts = [
            f"{h['title']} | {s}"
            for h, s in zip(user["history"], summaries)
        ]
        item_embs = embed_texts(item_texts).tolist() if item_texts else []
        trait_emb = embed_texts([" | ".join(traits)]).tolist()[0] if traits else None

        db.append({
            "user_id": uid,
            "summaries": summaries,
            "traits": traits,
            "qa": qa,
            "item_texts": item_texts,
            "item_embs": item_embs,
            "trait_emb": trait_emb,
        })

        # Checkpoint after every user — safe to re-run after a rate-limit crash
        with open(out_path, "w") as f:
            json.dump(db, f)
        print(f"  [checkpoint] {len(db)} users saved -> {out_path}")

        built_this_run = len(db) - len(done_ids)
        if built_this_run > 0:
            elapsed = time.time() - t0
            rate = built_this_run / elapsed
            remaining = sum(1 for u in users if u["user_id"] not in done_ids) - built_this_run
            eta = remaining / rate if rate > 0 else 0
            print(f"  ... {rate:.2f} users/sec, ETA {eta/60:.1f} min")

    print(f"[done] persona DB -> {out_path} ({len(db)} users total)")


# ---------------------------------------------------------------------------
# Step 4: Retrieval + prediction
# ---------------------------------------------------------------------------
# Pick the user's own past reviews most related to the target product.
def retrieve_own(user_db: dict, target_title: str, target_emb: np.ndarray,
                 top_k: int) -> List[int]:
    """Return indices into user_db['summaries']/['item_texts'] of top-k similar items."""
    if top_k <= 0 or not user_db["item_embs"]:
        return []
    embs = np.asarray(user_db["item_embs"], dtype=np.float32)
    sims = embs @ target_emb / (
        (np.linalg.norm(embs, axis=1) * np.linalg.norm(target_emb) + 1e-9)
    )
    idx = np.argsort(-sims)[:top_k]
    return idx.tolist()


# Find other users whose inferred personas are closest to this user.
def find_neighbor_users(user_db: dict, all_dbs: List[dict], top_k: int) -> List[int]:
    """Return indices of the top-k users with most similar trait_emb."""
    if top_k <= 0 or user_db["trait_emb"] is None:
        return []
    me = np.asarray(user_db["trait_emb"], dtype=np.float32)
    scored = []
    for j, other in enumerate(all_dbs):
        if other["user_id"] == user_db["user_id"] or other["trait_emb"] is None:
            continue
        other_emb = np.asarray(other["trait_emb"], dtype=np.float32)
        scored.append((cosine(me, other_emb), j))
    scored.sort(reverse=True)
    return [j for _, j in scored[:top_k]]


# Predict one held-out rating using persona, own history, and optional neighbors.
def predict_one(user: dict, user_db: dict, all_dbs: List[dict],
                model: str, item_topk: int,
                neighbor_topk: int, item_topk_collab: int) -> Tuple[Optional[int], dict]:
    target = user["target"]
    target_title = target["title"] or target["item_id"]
    target_emb = embed_texts([target_title])[0]

    # own retrieval
    own_idx = retrieve_own(user_db, target_title, target_emb, item_topk)
    own_lines = []
    for idx in own_idx:
        h = user["history"][idx]
        s = user_db["summaries"][idx]
        own_lines.append(f"- [{h['rating']}/5] {h['title'] or h['item_id']}: {s}")
    own_items_block = "\n".join(own_lines) if own_lines else "(none retrieved)"

    # collaborative retrieval
    collab_block = ""
    if neighbor_topk > 0 and item_topk_collab > 0:
        neighbors = find_neighbor_users(user_db, all_dbs, neighbor_topk)
        collab_lines = []
        for j in neighbors:
            nb = all_dbs[j]
            if not nb["item_embs"]:
                continue
            nb_embs = np.asarray(nb["item_embs"], dtype=np.float32)
            sims = nb_embs @ target_emb / (
                (np.linalg.norm(nb_embs, axis=1) * np.linalg.norm(target_emb) + 1e-9)
            )
            top = np.argsort(-sims)[:item_topk_collab]
            for k in top:
                collab_lines.append(f"- {nb['item_texts'][k]}")
        if collab_lines:
            collab_block = COLLAB_BLOCK_TEMPLATE.format(
                collab_items="\n".join(collab_lines)
            )

    prompt = PREDICT_PROMPT.format(
        traits=", ".join(user_db["traits"]) or "(none)",
        own_items=own_items_block,
        collab_block=collab_block,
        target_title=target_title,
    )

    resp = chatbot(prompt, model=model)
    pred = parse_rating(resp or "")
    return pred, {
        "prompt_chars": len(prompt),
        "response": resp,
        "own_retrieved": own_idx,
    }


# Run prediction for every user and write aggregate metrics plus row outputs.
def predict_all(users_path: str, db_path: str, model: str,
                item_topk: int, neighbor_topk: int, item_topk_collab: int,
                out_path: str, limit: int = 0):
    with open(users_path) as f:
        users = json.load(f)
    with open(db_path) as f:
        all_dbs = json.load(f)
    by_id = {d["user_id"]: d for d in all_dbs}

    if limit > 0:
        users = users[:limit]

    rows = []
    errs, correct, abs_err, sq_err = 0, 0, 0.0, 0.0
    for i, user in enumerate(users):
        udb = by_id.get(user["user_id"])
        if udb is None:
            print(f"[skip] no persona DB for {user['user_id']}")
            continue
        pred, info = predict_one(user, udb, all_dbs, model,
                                 item_topk, neighbor_topk, item_topk_collab)
        gold = user["target"]["rating"]
        ok = pred is not None
        row = {
            "user_id": user["user_id"],
            "target_item": user["target"]["item_id"],
            "gold": gold,
            "pred": pred,
            "prompt_chars": info["prompt_chars"],
        }
        rows.append(row)
        if not ok:
            errs += 1
        else:
            if pred == gold:
                correct += 1
            abs_err += abs(pred - gold)
            sq_err += (pred - gold) ** 2
        if (i + 1) % 10 == 0:
            n_ok = (i + 1) - errs
            acc = correct / n_ok if n_ok else 0
            mae = abs_err / n_ok if n_ok else 0
            print(f"[predict {i+1}/{len(users)}] acc={acc:.3f} MAE={mae:.3f} errs={errs}")

    n_ok = len(rows) - errs
    metrics = {
        "n": len(rows),
        "n_parsed": n_ok,
        "parse_errors": errs,
        "accuracy": correct / n_ok if n_ok else 0.0,
        "MAE": abs_err / n_ok if n_ok else 0.0,
        "RMSE": math.sqrt(sq_err / n_ok) if n_ok else 0.0,
        "avg_prompt_chars": sum(r["prompt_chars"] for r in rows) / len(rows) if rows else 0,
        "config": {
            "model": model,
            "item_topk": item_topk,
            "neighbor_topk": neighbor_topk,
            "item_topk_collab": item_topk_collab,
            "method": "persona_db_collab" if neighbor_topk > 0 else "persona_db",
        },
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "rows": rows}, f, indent=2)
    print(f"[done] {metrics}")
    print(f"[done] -> {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
# Parse CLI arguments and dispatch to build or predict mode.
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--users", required=True)
    b.add_argument("--out_db", required=True)
    b.add_argument("--model", default="gpt-5.2")
    b.add_argument("--limit", type=int, default=0)

    r = sub.add_parser("predict")
    r.add_argument("--users", required=True)
    r.add_argument("--db", required=True)
    r.add_argument("--model", default="gpt-5.2")
    r.add_argument("--item_topk", type=int, default=5)
    r.add_argument("--neighbor_topk", type=int, default=0)
    r.add_argument("--item_topk_collab", type=int, default=2)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "build":
        build_persona_db(args.users, args.out_db, args.model, args.limit)
    elif args.cmd == "predict":
        predict_all(args.users, args.db, args.model,
                    args.item_topk, args.neighbor_topk, args.item_topk_collab,
                    args.out, args.limit)


if __name__ == "__main__":
    main()