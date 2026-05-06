#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODELS=( "gpt-5.2" "gpt-4o-mini" )
[ -n "${ANTHROPIC_API_KEY:-}" ] && MODELS+=( "claude-haiku-4-5-20251001" )
[ -n "${OPENROUTER_API_KEY:-}" ] && MODELS+=( "meta-llama/llama-3.3-70b-instruct" )

mkdir -p results logs

for MODEL in "${MODELS[@]}"; do
    TAG=$(echo "$MODEL" | tr '/:.' '___')
    echo
    echo "============================================================"
    echo "== MODEL: $MODEL  (tag=$TAG)"
    echo "============================================================"

    if [ ! -f "results/baseline_${TAG}.json" ]; then
        echo "[baseline] $MODEL"
        python3 amazon/predict_baseline.py \
            --users data/Amazon/users.json \
            --model "$MODEL" --item_topk 5 \
            --out "results/baseline_${TAG}.json" \
            2>&1 | tee "logs/baseline_${TAG}.log"
    else
        echo "[baseline] already done, skipping"
    fi

    if [ ! -f "data/Amazon/personas_${TAG}.json" ]; then
        echo "[persona] build DB  $MODEL"
        python3 amazon/predict_amazon.py build \
            --users data/Amazon/users.json \
            --out_db "data/Amazon/personas_${TAG}.json" \
            --model "$MODEL" \
            2>&1 | tee "logs/persona_build_${TAG}.log"
    else
        echo "[persona] DB already built, skipping"
    fi

    if [ ! -f "results/persona_${TAG}.json" ]; then
        echo "[persona] predict solo  $MODEL"
        python3 amazon/predict_amazon.py predict \
            --users data/Amazon/users.json \
            --db "data/Amazon/personas_${TAG}.json" \
            --model "$MODEL" --item_topk 5 --neighbor_topk 0 \
            --out "results/persona_${TAG}.json" \
            2>&1 | tee "logs/persona_predict_${TAG}.log"
    else
        echo "[persona solo] already done, skipping"
    fi

    if [ ! -f "results/persona_collab_${TAG}.json" ]; then
        echo "[persona] predict collab  $MODEL"
        python3 amazon/predict_amazon.py predict \
            --users data/Amazon/users.json \
            --db "data/Amazon/personas_${TAG}.json" \
            --model "$MODEL" --item_topk 5 --neighbor_topk 3 --item_topk_collab 2 \
            --out "results/persona_collab_${TAG}.json" \
            2>&1 | tee "logs/persona_collab_${TAG}.log"
    else
        echo "[persona collab] already done, skipping"
    fi
done

echo
echo "== All Part 2 runs complete =="
python3 scripts/aggregate_results.py --results_dir results --out results/summary.md
echo "[done] see results/summary.md"
