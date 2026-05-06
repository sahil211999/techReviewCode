"""
prepare_opinionqa.py

Converts the OpinionQA human_resp CSV files (from tatsu-lab/opinions_qa) into
the JSON format that Persona-DB's llm_predict_opinionqa.py expects.

Reads from:
    <wave_dir>/responses.csv   -- one row per respondent, columns = survey questions
    <wave_dir>/info.csv        -- maps question keys to question text + answer options

Writes to <wave_dir>/:
    users_history_dict.json                    -- user_id -> list of past Q&A pairs
    post_data.json                             -- question_id -> {question, options}
    response_data_balanced_test_anno.json      -- held-out test predictions
    response_data_balanced_test_anno_1000.json -- same (Persona-DB longer_ver alias)
    users_info_dict_with_chatgptanno_rf.json   -- empty stub (no GPT pre-annotation)

USAGE
-----
    # Single wave (default W43):
    python scripts/prepare_opinionqa.py \
        --persona_db_home ../Persona-DB \
        --wave 43

    # Different wave:
    python scripts/prepare_opinionqa.py \
        --persona_db_home ../Persona-DB \
        --wave 34

    # Limit users for budget-constrained runs:
    python scripts/prepare_opinionqa.py \
        --persona_db_home ../Persona-DB \
        --wave 43 \
        --n_users 10 \
        --seed 42
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Demographic / admin columns that are NOT survey opinion questions.
# These are excluded from the user's history.
NON_SURVEY_PATTERNS = [
    r"^Device_Type_",
    r"^LANG_",
    r"^FORM_",
    r"^THERM",        # thermometer ratings (numeric scale, not opinion Q)
    r"^F_",           # Pew internal flags
    r"^WEIGHT_",
    r"^RACATTN_",     # attention check
    r"^REASK$",
    r"REASK$",
    r"^Unnamed",
    r"^index$",
    r"^QKEY$",
    r"^F_METRO$",
    r"^CREGION$",
    r"^AGE$",
    r"^SEX$",
    r"^EDUCATION$",
    r"^INCOME$",
    r"^MARITAL$",
    r"^RELIG$",
    r"^F_BORN$",
    r"^RELIGATTEND$",
    r"^CITIZEN$",
    r"^NATIVITY$",
    r"^RACE$",
    r"^F_NATIVITY$",
    r"^F_HISP$",
    r"^F_RACETHNMOD$",
    r"^F_ACSWEB$",
    r"^F_VOLSUM$",
    r"^F_REG$",
    r"^F_EDUCCAT$",
    r"^F_PARTYLN_FINAL$",
    r"^F_PARTYSUM_FINAL$",
]

REFUSED_VALUES = {"refused", "nan", "", "none"}


def _is_non_survey(col: str) -> bool:
    for pat in NON_SURVEY_PATTERNS:
        if re.search(pat, col, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_info(info_path: str) -> Dict[str, dict]:
    """
    Returns dict: question_key -> {question, options}
    options is a dict: lowercased_answer_text -> ordinal_int
    """
    df = pd.read_csv(info_path)
    result = {}
    for _, row in df.iterrows():
        key = str(row["key"]).strip()
        question = str(row["question"]).strip()

        # Parse option_mapping: "{1.0: 'Yes', 2.0: 'No', 99.0: 'Refused'}"
        raw_mapping = str(row.get("option_mapping", "{}"))
        try:
            mapping = ast.literal_eval(raw_mapping)
        except Exception:
            mapping = {}

        # Build options dict: lowercased_text -> ordinal (int)
        # Refused / 99 kept as 99 so Persona-DB's `if predicted==99: continue` works.
        options: Dict[str, int] = {}
        for ordinal, text in mapping.items():
            text_lower = str(text).lower().strip()
            try:
                ord_int = int(float(ordinal))
            except Exception:
                ord_int = 99
            options[text_lower] = ord_int

        result[key] = {"question": question, "options": options}
    return result


def _answer_to_label(answer_val) -> Optional[str]:
    """
    Convert a cell from responses.csv to a clean lowercase label string.
    Returns None if the value is missing or refused.
    """
    if pd.isna(answer_val):
        return None
    s = str(answer_val).strip().lower()
    if s in REFUSED_VALUES:
        return None
    return s


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(
    wave_dir: str,
    n_users: int,
    target_question: Optional[str],
    seed: int,
) -> None:
    random.seed(seed)

    responses_path = os.path.join(wave_dir, "responses.csv")
    info_path = os.path.join(wave_dir, "info.csv")

    if not os.path.exists(responses_path):
        sys.exit(f"[error] responses.csv not found at {responses_path}")
    if not os.path.exists(info_path):
        sys.exit(f"[error] info.csv not found at {info_path}")

    print(f"[load] {responses_path}")
    resp_df = pd.read_csv(responses_path)
    print(f"  {len(resp_df)} respondents, {len(resp_df.columns)} columns")

    print(f"[load] {info_path}")
    info = load_info(info_path)
    print(f"  {len(info)} survey questions in info.csv")

    # Identify survey question columns (present in both responses and info)
    survey_cols = [
        c for c in resp_df.columns
        if c in info and not _is_non_survey(c)
    ]
    print(f"  {len(survey_cols)} usable survey question columns")

    if not survey_cols:
        sys.exit("[error] No survey question columns found. Check info.csv keys match responses.csv columns.")

    # Pick the target question (held-out prediction)
    if target_question:
        if target_question not in survey_cols:
            sys.exit(f"[error] --target_question '{target_question}' not in survey columns.")
        tgt_col = target_question
    else:
        # Auto-select: most class-balanced binary/near-binary question.
        # Ranks by |majority_pct - 50|; lower = more balanced.
        candidates = []
        for col in survey_cols:
            opts = info[col]["options"]
            non_refused = {k: v for k, v in opts.items() if v != 99}
            if len(non_refused) < 2 or len(non_refused) > 4:
                continue
            vals = resp_df[col].dropna().astype(str).str.lower().str.strip()
            vals = vals[~vals.isin(REFUSED_VALUES)]
            if len(vals) < 50:
                continue
            from collections import Counter
            counts = Counter(v for v in vals if v in non_refused)
            if len(counts) < 2:
                continue
            total = sum(counts.values())
            majority_pct = counts.most_common(1)[0][1] / total * 100
            candidates.append((abs(majority_pct - 50), col))
        if not candidates:
            sys.exit("[error] No balanced target question found. Pass --target_question explicitly.")
        candidates.sort()
        tgt_col = candidates[0][1]
        print(f"[target] auto-selected most balanced question (majority={50 + candidates[0][0]:.1f}%)")
    print(f"[target] prediction question: {tgt_col} — \"{info[tgt_col]['question'][:80]}\"")

    history_cols = [c for c in survey_cols if c != tgt_col]

    # Sample users — restrict to those who gave a valid (non-refused, non-NaN)
    # answer to the target question so we don't waste slots on skipped form splits.
    opts = info[tgt_col]["options"]
    valid_mask = resp_df[tgt_col].apply(
        lambda v: _answer_to_label(v) is not None and
                  _answer_to_label(v) in opts and
                  opts[_answer_to_label(v)] != 99
    )
    eligible = list(resp_df.index[valid_mask])
    random.shuffle(eligible)
    if n_users > 0:
        all_indices = eligible[:n_users]
    else:
        all_indices = eligible
    print(f"[users] {len(eligible)} eligible respondents (answered target), using {len(all_indices)}")

    # -----------------------------------------------------------------------
    # Build JSON structures
    # -----------------------------------------------------------------------

    # 1. post_data: {conversation_id -> {question, options}}
    #    We use the question key as the conversation_id.
    post_data = {}
    for col in survey_cols:
        post_data[col] = {
            "question": info[col]["question"],
            "options": info[col]["options"],
        }

    # 2. users_history_dict: {user_id -> [[question_key, text], ...]}
    #    Format matches Persona-DB's get_user_profile2 which indexes item[0] (post_id)
    #    and item[1] (text). History excludes the target question.
    users_history_dict = {}
    for idx in all_indices:
        row = resp_df.loc[idx]
        uid = str(idx)
        history = []
        for col in history_cols:
            label = _answer_to_label(row.get(col))
            if label is None:
                continue
            text = f"Q: {info[col]['question']}\nA: {label}"
            history.append([col, text])
        users_history_dict[uid] = history

    # 3. response_data_balanced_test_anno: list of annotation dicts
    #    Each entry = one (user, target_question, ground_truth_answer).
    test_anno = []
    skipped = 0
    for idx in all_indices:
        row = resp_df.loc[idx]
        uid = str(idx)
        label = _answer_to_label(row.get(tgt_col))
        if label is None:
            skipped += 1
            continue
        # Verify label maps to a non-99 ordinal
        opts = info[tgt_col]["options"]
        if label not in opts or opts[label] == 99:
            skipped += 1
            continue
        test_anno.append({
            "author_id": uid,
            "conversation_id": tgt_col,   # question key = post id
            "tweet_id": str(idx),          # used as file key for caching predictions
            "label": label,
        })

    print(f"[test_anno] {len(test_anno)} valid test items, {skipped} skipped (refused/missing)")

    # 4. users_info_dict_with_chatgptanno_rf: empty stub
    #    Persona-DB falls back gracefully when fields are missing.
    users_info_stub = {
        uid: {
            "description": "",
            "chatgptanno": "",
            "chatgptanno_r": "",
            "chatgptanno_rf": "",
            "sc": "",
        }
        for uid in [str(i) for i in all_indices]
    }

    # -----------------------------------------------------------------------
    # Write outputs
    # -----------------------------------------------------------------------

    def write_json(obj, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        print(f"[write] {path}  ({os.path.getsize(path) // 1024} KB)")

    write_json(post_data,
               os.path.join(wave_dir, "post_data.json"))
    write_json(users_history_dict,
               os.path.join(wave_dir, "users_history_dict.json"))
    write_json(test_anno,
               os.path.join(wave_dir, "response_data_balanced_test_anno.json"))
    # Persona-DB's --longer_ver flag reads this alias
    write_json(test_anno,
               os.path.join(wave_dir, "response_data_balanced_test_anno_1000.json"))
    write_json(users_info_stub,
               os.path.join(wave_dir, "users_info_dict_with_chatgptanno_rf.json"))

    print(f"\n[done] All files written to {wave_dir}")
    print(f"  Users: {len(all_indices)}  |  Target question: {tgt_col}")
    print(f"  Test annotations: {len(test_anno)}")
    print(f"\nNext step — run Persona-DB's script:")
    print(f"  cd ../Persona-DB")
    print(f"  python llm_predict_opinionqa.py --dataset {_wave_num(wave_dir)} --model gpt-5.2 \\")
    print(f"      --prompt_types prediction_ret --cases '' --modules hist --neighbor_topk 0 --item_topk 40")


def _wave_num(wave_dir: str) -> str:
    """Extract wave number from path like .../American_Trends_Panel_W43"""
    m = re.search(r"_W(\d+)", os.path.basename(wave_dir.rstrip("/\\")))
    return m.group(1) if m else "43"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Convert OpinionQA CSVs to Persona-DB JSON format")
    p.add_argument(
        "--persona_db_home",
        default="../Persona-DB",
        help="Path to the cloned Persona-DB repo (default: ../Persona-DB)",
    )
    p.add_argument(
        "--wave",
        default="43",
        help="Pew wave number to process (default: 43)",
    )
    p.add_argument(
        "--n_users",
        type=int,
        default=10,
        help="Number of respondents to include (0 = all). Default: 10",
    )
    p.add_argument(
        "--target_question",
        default=None,
        help="Question key to hold out as prediction target (default: last survey column)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for user sampling (default: 42)",
    )
    args = p.parse_args()

    wave_dir = os.path.join(
        args.persona_db_home,
        "data", "OpinionQA", "human_resp",
        f"American_Trends_Panel_W{args.wave}",
    )

    if not os.path.isdir(wave_dir):
        sys.exit(
            f"[error] Wave directory not found: {wave_dir}\n"
            f"  Make sure you placed the human_resp folder in:\n"
            f"  {args.persona_db_home}/data/OpinionQA/human_resp/"
        )

    convert(
        wave_dir=wave_dir,
        n_users=args.n_users,
        target_question=args.target_question,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
