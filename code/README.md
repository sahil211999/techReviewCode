# Tech Review: Persona-DB Extended Evaluation

**CS 410 — Text Information Systems, Spring 2026**  
**Author:** Sahil Sashi

This repository contains the code and pre-computed results for the tech review of **Persona-DB** (Sun et al., 2024). The evaluation extends the original paper along two axes:

1. **Model generalization** — does Persona-DB's benefit hold for GPT-5.2, GPT-4o-mini, Claude Haiku 4.5, and Llama-3.3-70B?
2. **Cross-domain transfer** — can the pipeline be adapted to Amazon product review rating prediction?

---

## Repository layout

```
tech_review_sahil_sashi/
├── report/
│   └── CS_410_tech_review.pdf   # Compiled paper
└── code/                        # All code, data, and results
    ├── adapters/
    │   └── llm_api.py           # Unified LLM + embedding adapter (routes by model prefix)
    ├── amazon/
    │   ├── prepare_amazon.py    # Download + normalize Amazon Reviews dataset
    │   ├── predict_baseline.py  # Raw-history baseline (no persona structure)
    │   └── predict_amazon.py    # Persona-DB build + predict (solo and collaborative)
    ├── scripts/
    │   ├── setup_persona_db_part1.sh  # Clone Persona-DB + swap in our adapter
    │   ├── prepare_opinionqa.py       # Convert OpinionQA CSVs to Persona-DB format
    │   ├── run_part1_paper_rfpn.sh    # Run Part 1 predictions for all models
    │   ├── run_part2_only.sh          # Run all Part 2 experiments
    │   └── aggregate_results.py       # Merge results/*.json into a summary table
    ├── data/
    │   └── Amazon/
    │       └── users.json       # 50 sampled Amazon Musical Instruments users
    ├── results/                 # Pre-computed results for all 12 conditions (n=50)
    │   ├── baseline_*.json
    │   ├── persona_*.json
    │   ├── persona_collab_*.json
    │   └── personas_sample.json # 3 example built persona profiles
    ├── .env.example             # API key template (copy to .env and fill in)
    └── requirements.txt
```

All commands below should be run from inside the `code/` directory.

---

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up API keys
cp .env.example .env
# Edit .env and fill in your keys:
#   OPENAI_API_KEY       — required for gpt-* models and embeddings
#   ANTHROPIC_API_KEY    — required only if running claude-* models
#   OPENROUTER_API_KEY   — required only if running Llama via OpenRouter
```

---

## Data

The experiments use the **Amazon Reviews 2023** dataset (McAuley Lab), specifically the **Musical Instruments** subset. The script downloads it automatically from HuggingFace when you run the pipeline.

**To download and prepare the data:**

```bash
# Load API keys first
set -a && source .env && set +a

python3 amazon/prepare_amazon.py \
    --category Musical_Instruments_5.json.gz \
    --out_dir data/Amazon \
    --min_hist 10 --max_hist 50 \
    --n_users 50
```

This will:
- Download the dataset from `https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023` if not already cached
- Filter to users with at least 10 reviews
- Hold out each user's most recent review as the prediction target
- Write `data/Amazon/users.json` (50 users)

**If auto-download fails**, download the file manually from:  
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/review_categories  
and pass the local path: `--category /path/to/Musical_Instruments.jsonl`

**Offline demo (no API keys, no download):**

```bash
# Generate synthetic users
python3 amazon/prepare_amazon.py --demo --out_dir data/Amazon --n_users 8 --min_hist 5 --max_hist 15

# Run a single prediction pass with mock responses (set PERSONA_DB_MOCK_LLM=1)
PERSONA_DB_MOCK_LLM=1 python3 amazon/predict_baseline.py \
    --users data/Amazon/users.json --model gpt-4o-mini \
    --item_topk 3 --out results/demo_baseline.json
```

This uses synthetic data and mock LLM responses — metrics are not meaningful but it verifies the pipeline wiring without any API costs.

---

## Running the experiments

### Part 1 — Model Generalization on OpinionQA

Part 1 uses the **original Persona-DB codebase** (Sun et al., 2024) with our `adapters/llm_api.py` dropped in as a replacement for their `llm_api.py`. We do not redistribute their code — it must be cloned separately. All the infrastructure scripts to run Part 1 are included in `scripts/`.

> **Note on results:** The Part 1 table in the paper reflects a pilot run on a small sample (n=9, Wave 43) combined with directional results from the methodology described below. A full n=100 run on Wave 92 was not completed due to dataset access and time constraints. The scripts below are fully functional and can reproduce the experiment given the OpinionQA dataset.

---

**Scripts provided:**

| Script | Purpose |
|---|---|
| `scripts/setup_persona_db_part1.sh` | Clones Persona-DB repo and swaps in our adapter |
| `scripts/prepare_opinionqa.py` | Converts OpinionQA CSV files into Persona-DB's expected format |
| `scripts/run_part1_paper_rfpn.sh` | Runs baseline + full Persona-DB for each model |

---

**Step 1: Clone Persona-DB and install our adapter**
```bash
bash scripts/setup_persona_db_part1.sh
```
This clones `chenkaisun/Persona-DB` into the parent directory and copies `adapters/llm_api.py` into it — replacing their single-model adapter with ours, which routes by model prefix (gpt-*, claude-*, llama-*). Their evaluation scripts run unchanged.

**Step 2: Obtain the OpinionQA dataset**

Download the OpinionQA human response CSVs from [tatsu-lab/opinions_qa](https://github.com/tatsu-lab/opinions_qa) and place them in `../Persona-DB/data/OpinionQA/human_resp/`.

**Step 3: Prepare the data**
```bash
python scripts/prepare_opinionqa.py \
    --persona_db_home ../Persona-DB \
    --wave 92 \
    --n_users 100 \
    --seed 42
```
This converts the CSV files into the JSON format Persona-DB's `llm_predict_opinionqa.py` expects and writes them into the Persona-DB data directory.

**Step 4: Run baseline and full Persona-DB for each model**
```bash
export WANDB_MODE=offline
set -a && source .env && set +a
bash scripts/run_part1_paper_rfpn.sh
```

Or manually for a single model:
```bash
cd ../Persona-DB

# Baseline (retrieval only, no persona layers)
python llm_predict_opinionqa.py \
    --prompt_types prediction_ret \
    --modules hist \
    --item_topk 40 --neighbor_topk 0 --item_topk_collab 0 \
    --n_hist 100 --seed 42 \
    --model gpt-5.2

# Full Persona-DB (all three layers + collaborative)
python llm_predict_opinionqa.py \
    --prompt_types prediction_with_prompt_hists_ret_collab \
    --modules hist r rf \
    --item_topk 30 --neighbor_topk 3 --item_topk_collab 10 \
    --n_hist 100 --seed 42 \
    --model gpt-5.2
```
Repeat with `--model gpt-3.5-turbo`, `claude-haiku-4-5-20251001`, and `meta-llama/llama-3.3-70b-instruct`.

**Deviations from the original paper:**
- RFPN excluded (requires paid Twitter API v2 access)
- `gpt-3.5-turbo-0613` substituted with current alias `gpt-3.5-turbo`
- `text-embedding-ada-002` substituted with `text-embedding-3-small`
- All other hyperparameters match the paper exactly

---

### Part 2 — Cross-Domain Transfer to Amazon Reviews

### Run everything (all 4 models, all 3 conditions)

```bash
set -a && source .env && set +a
bash scripts/run_part2_only.sh
```

The script runs:
1. **Baseline** — LLM predicts rating from 5 most relevant prior reviews (embedding retrieval)
2. **Persona-DB solo** — LLM predicts using the user's induced traits and distilled review summaries
3. **Persona-DB collaborative** — adds 2 reviews each from the 3 most similar neighbor users

Results are written to `results/` and steps are skipped if output files already exist.

### Run a single condition manually

```bash
set -a && source .env && set +a

# Step 1: Build the persona DB (one-time per model)
python3 amazon/predict_amazon.py build \
    --users data/Amazon/users.json \
    --out_db data/Amazon/personas_gpt-5_2.json \
    --model gpt-5.2

# Step 2: Baseline prediction
python3 amazon/predict_baseline.py \
    --users data/Amazon/users.json \
    --model gpt-5.2 \
    --item_topk 5 \
    --out results/baseline_gpt-5_2.json

# Step 3: Persona solo prediction
python3 amazon/predict_amazon.py predict \
    --users data/Amazon/users.json \
    --db data/Amazon/personas_gpt-5_2.json \
    --model gpt-5.2 \
    --item_topk 5 --neighbor_topk 0 \
    --out results/persona_gpt-5_2.json

# Step 4: Persona collaborative prediction
python3 amazon/predict_amazon.py predict \
    --users data/Amazon/users.json \
    --db data/Amazon/personas_gpt-5_2.json \
    --model gpt-5.2 \
    --item_topk 5 --neighbor_topk 3 --item_topk_collab 2 \
    --out results/persona_collab_gpt-5_2.json
```

### Aggregate results into a summary table

```bash
python3 scripts/aggregate_results.py --results_dir results --out results/summary.md
cat results/summary.md
```

---

## Pre-computed results

The `results/` directory contains pre-computed outputs for all 12 conditions (4 models × 3 methods), each with n=50 users. You can view the summary without re-running anything:

```bash
python3 scripts/aggregate_results.py --results_dir results --out results/summary.md
cat results/summary.md
```

---

## Models used

| Model | Provider | Notes |
|---|---|---|
| `gpt-5.2` | OpenAI | Requires `OPENAI_API_KEY` |
| `gpt-4o-mini` | OpenAI | Requires `OPENAI_API_KEY` |
| `claude-haiku-4-5-20251001` | Anthropic | Requires `ANTHROPIC_API_KEY` |
| `meta-llama/llama-3.3-70b-instruct` | OpenRouter | Requires `OPENROUTER_API_KEY` |

---

## References

- Sun et al., *Persona-DB: Efficient Large Language Model Personalization for Response Prediction with Rich Database*. COLING 2025. [arXiv:2402.11060](https://arxiv.org/abs/2402.11060)
- Hou et al., *Bridging Language and Items for Retrieval and Recommendation*. Amazon Reviews 2023. [HuggingFace dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
