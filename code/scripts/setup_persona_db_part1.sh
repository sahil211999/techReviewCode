#!/usr/bin/env bash
# Clone upstream Persona-DB (Part 1) and install this repo's llm_api drop-in.
# Run from persona-db-ext repo root:  bash scripts/setup_persona_db_part1.sh
#
# After this, follow Persona-DB's README for datasets, then run llm_predict.py
# with your chosen --model (you may need to add that flag to their argparse).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
TARGET="$PARENT/Persona-DB"

if [ ! -d "$TARGET/.git" ]; then
    echo "[part1] cloning Persona-DB -> $TARGET"
    git clone --depth 1 https://github.com/chenkaisun/Persona-DB.git "$TARGET"
else
    echo "[part1] repo exists: $TARGET"
fi

echo "[part1] copying adapters/llm_api.py -> $TARGET/llm_api.py"
cp "$ROOT/adapters/llm_api.py" "$TARGET/llm_api.py"
echo "[part1] done. Next: cd $TARGET && export OPENAI_API_KEY=... && python llm_predict.py ..."
