#!/bin/bash
# New DETECT runs for one dataset (Table 1 rows, X1 self-consistency, X2), in priority order.
# Usage, from the repo root: bash scripts/run_detect_experiments.sh <mediasum|meetingbank> [limit_docs]
# Set CUDA_VISIBLE_DEVICES to pick the GPU.
# A failed step is logged and skipped, and so are the steps that need its output.

DS=$1
LIMIT=${2:-}
LIM=""; ROUNDS=10
if [ -n "$LIMIT" ]; then LIM="--limit $LIMIT"; ROUNDS=2; fi

DATA=data/tofueval/$DS.json
VAN=data/debate_output_$DS       # notebooks 1 and 2: Qwen and Gemma alone and their debate, file 1 is round 0
OUT=${OUT_ROOT:-outputs}/$DS     # test runs use OUT_ROOT=outputs_test
mkdir -p "$OUT"

step() {  # step <name> <command...>
  local name=$1; shift
  echo "=== [$DS] $name  start $(date +%H:%M:%S)"
  if "$@"; then echo "=== [$DS] $name  done $(date +%H:%M:%S)"
  else echo "=== [$DS] $name  FAILED $(date +%H:%M:%S)"; fi
}
have() { [ -f "$1" ]; }

# 1. MiniCheck alone (Table 1 baseline and X2 partner)
step minicheck python src/minicheck_detect.py --data $DATA --out $OUT/${DS}_detect_minicheck.json $LIM

# 2-4. Gemma: 3 samples (self-consistency, 2xGemma round 0), 2xGemma debate, Gemma vs MiniCheck
step gemma_samples python src/detect.py --model gemma --data $DATA --out $OUT/${DS}_detect_gemma.json --sample 3 $LIM
have $OUT/${DS}_detect_gemma_s2.json && step 2xgemma_debate python src/detect_debate.py --model gemma \
  --a $OUT/${DS}_detect_gemma_s1.json --b $OUT/${DS}_detect_gemma_s2.json \
  --out_prefix $OUT/${DS}_2xgemma --sample --rounds $ROUNDS $LIM
have $OUT/${DS}_detect_minicheck.json && step x2_gemma python src/detect_debate.py --model gemma \
  --a $VAN/${DS}_detect_gemma1.json --b $OUT/${DS}_detect_minicheck.json \
  --out_prefix $OUT/${DS}_x2gemma --fixed_b --rounds $ROUNDS $LIM

# 5-7. Same for Qwen
step qwen_samples python src/detect.py --model qwen --data $DATA --out $OUT/${DS}_detect_qwen.json --sample 3 $LIM
have $OUT/${DS}_detect_qwen_s2.json && step 2xqwen_debate python src/detect_debate.py --model qwen \
  --a $OUT/${DS}_detect_qwen_s1.json --b $OUT/${DS}_detect_qwen_s2.json \
  --out_prefix $OUT/${DS}_2xqwen --sample --rounds $ROUNDS $LIM
have $OUT/${DS}_detect_minicheck.json && step x2_qwen python src/detect_debate.py --model qwen \
  --a $VAN/${DS}_detect_qwen1.json --b $OUT/${DS}_detect_minicheck.json \
  --out_prefix $OUT/${DS}_x2qwen --fixed_b --rounds $ROUNDS $LIM

echo "=== [$DS] all steps finished $(date +%H:%M:%S)"
