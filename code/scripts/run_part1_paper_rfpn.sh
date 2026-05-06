#!/usr/bin/env bash
# Run Persona-DB (upstream) RFPN experiments with Sun et al. (COLING 2025) main-table settings:
#   - Retrieval capacity 40 total (§3.3): 30 self + 10 collaborator (25% collaborative mix).
#   - Same split for "retrieval-style" baseline: 40 items from self, 0 neighbors / 0 collab items.
#   - History window: n_hist=100 (upstream default; matches long-context RFPN setup).
#   - Fixed seed per run (pass --seed; default 42).
#   - Embeddings stay whatever upstream llm_predict.py uses (paper: text-embedding-ada-002).
#
# Only the chat model should change: pass models via PART1_MODELS or a single MODEL.
#
# Prerequisites:
#   1) Clone Persona-DB and install its deps (their README).
#   2) Populate data/CNN/ per their data.txt / response_forecasting pointers.
#   3) API keys in env (or source this repo's .env from repo root).
#
# Usage (from code_tech_review root):
#   export PERSONA_DB_HOME="/path/to/Persona-DB"   # default: sibling ../Persona-DB
#   export PART1_MODELS="gpt-3.5-turbo-0613 gpt-5.2"   # optional; default below
#   export PAPER_CASE="lurker_hist_100_test"       # or longest_hist_300_test
#   bash scripts/run_part1_paper_rfpn.sh
#
# Notes:
#   - Sets WANDB_MODE=offline so wandb.init() does not require a login.
#   - Re-copies adapters/llm_api.py into the clone so routing matches this repo.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PERSONA_DB_HOME="${PERSONA_DB_HOME:-$(cd "$ROOT/.." && pwd)/Persona-DB}"
PART1_MODELS="${PART1_MODELS:-gpt-3.5-turbo-0613 gpt-5.2 gpt-4o-mini}"
PAPER_CASE="${PAPER_CASE:-lurker_hist_100_test}"
SEED="${SEED:-42}"

export WANDB_MODE="${WANDB_MODE:-offline}"

if [ ! -d "$PERSONA_DB_HOME" ]; then
    echo "[part1] ERROR: PERSONA_DB_HOME not found: $PERSONA_DB_HOME"
    echo "        Clone:  git clone https://github.com/chenkaisun/Persona-DB.git"
    exit 1
fi

if [ ! -f "$ROOT/adapters/llm_api.py" ]; then
    echo "[part1] ERROR: missing $ROOT/adapters/llm_api.py"
    exit 1
fi

if [ ! -d "$PERSONA_DB_HOME/data/CNN" ]; then
    echo "[part1] ERROR: expected CNN data dir missing: $PERSONA_DB_HOME/data/CNN"
    echo "        Follow Persona-DB README + data.txt / response_forecasting links."
    exit 1
fi

echo "[part1] copying llm_api drop-in -> $PERSONA_DB_HOME/llm_api.py"
cp "$ROOT/adapters/llm_api.py" "$PERSONA_DB_HOME/llm_api.py"

if [ -f "$ROOT/.env" ]; then
    echo "[part1] sourcing $ROOT/.env"
    set -a
    # shellcheck disable=SC1090
    source "$ROOT/.env"
    set +a
fi

cd "$PERSONA_DB_HOME"

# Paper §3.3: top-40 retrieval for baselines and Persona-DB; §3.3/3.4: 25% collaborative mix
# -> 30 from self + 10 from collaborators when JOIN is on; 40 from self when JOIN is off.
ITEM_SELF_FULL=40
ITEM_SELF_PDB=30
ITEM_COLLAB_PDB=10
NEIGHBOR_PDB=3

for MODEL in $PART1_MODELS; do
    echo
    echo "============================================================"
    echo "[part1] MODEL=$MODEL  case=$PAPER_CASE  seed=$SEED"
    echo "============================================================"

    echo "[part1] (A) Retrieval baseline — prompt prediction_ret, K=$ITEM_SELF_FULL self-only"
    python llm_predict.py \
        --prompt_types prediction_ret \
        --cases "$PAPER_CASE" \
        --neighbor_topk 0 \
        --item_topk "$ITEM_SELF_FULL" \
        --item_topk_collab 0 \
        --n_hist 100 \
        --modules hist \
        --model "$MODEL" \
        --seed "$SEED"

    echo "[part1] (B) Persona-DB — prompt prediction_with_prompt_hists_ret_collab, 30+10=40, neighbors=$NEIGHBOR_PDB"
    python llm_predict.py \
        --prompt_types prediction_with_prompt_hists_ret_collab \
        --cases "$PAPER_CASE" \
        --neighbor_topk "$NEIGHBOR_PDB" \
        --item_topk "$ITEM_SELF_PDB" \
        --item_topk_collab "$ITEM_COLLAB_PDB" \
        --n_hist 100 \
        --modules hist r rf \
        --model "$MODEL" \
        --seed "$SEED"
done

echo "[part1] done. Metrics are written by upstream code (wandb offline + local outputs under Persona-DB)."
