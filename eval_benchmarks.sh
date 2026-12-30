#!/usr/bin/env bash
# Evaluate BRM checkpoint on multiple benchmarks using lm-evaluation-harness
# Usage: bash eval_benchmarks.sh <model_path> <output_dir>

set -xeuo pipefail

MODEL_PATH=${1:-/workspace/1/BRM/global_step_800/hf_model}
OUTPUT_DIR=${2:-/workspace/1/eval_results}
DEVICE=${DEVICE:-cuda}

mkdir -p "$OUTPUT_DIR"

# Activate tbrm conda env
source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

echo "=========================================="
echo "Evaluating: $MODEL_PATH"
echo "Output dir: $OUTPUT_DIR"
echo "=========================================="

# 1. AIME 2024
echo ""
echo ">>> [1/7] AIME 2024"
lm-eval --model hf \
    --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
    --tasks aime24 \
    --batch_size auto \
    --output_path "$OUTPUT_DIR/aime24" \
    --device "$DEVICE" \
    2>&1 | tee "$OUTPUT_DIR/aime24.log"

# 2. AIME 2025
echo ""
echo ">>> [2/7] AIME 2025"
lm-eval --model hf \
    --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
    --tasks aime25 \
    --batch_size auto \
    --output_path "$OUTPUT_DIR/aime25" \
    --device "$DEVICE" \
    2>&1 | tee "$OUTPUT_DIR/aime25.log"

# 3. MATH-500
echo ""
echo ">>> [3/7] MATH-500"
lm-eval --model hf \
    --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
    --tasks hendrycks_math500 \
    --batch_size auto \
    --output_path "$OUTPUT_DIR/math500" \
    --device "$DEVICE" \
    2>&1 | tee "$OUTPUT_DIR/math500.log"

# 4. GPQA Diamond
echo ""
echo ">>> [4/7] GPQA Diamond"
lm-eval --model hf \
    --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
    --tasks gpqa_diamond_generative_n_shot \
    --batch_size auto \
    --output_path "$OUTPUT_DIR/gpqa_diamond" \
    --device "$DEVICE" \
    2>&1 | tee "$OUTPUT_DIR/gpqa_diamond.log"

# 5. Minerva Math 500
echo ""
echo ">>> [5/7] Minerva Math 500"
lm-eval --model hf \
    --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
    --tasks minerva_math500 \
    --batch_size auto \
    --output_path "$OUTPUT_DIR/minerva_math500" \
    --device "$DEVICE" \
    2>&1 | tee "$OUTPUT_DIR/minerva_math500.log"

echo ""
echo ">>> [6/7] AMC - custom evaluation needed (see amc_eval.py)"
echo ""
echo ">>> [7/7] Olympiad Bench - custom evaluation needed (see olympiad_eval.py)"

echo ""
echo "=========================================="
echo "All lm-eval benchmarks completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="

# Print summary
echo ""
echo "Summary:"
for bench in aime24 aime25 math500 gpqa_diamond minerva_math500; do
    result_file="$OUTPUT_DIR/$bench/results.json"
    if [ -f "$result_file" ]; then
        echo "  $bench:"
        python3 -c "
import json
with open('$result_file') as f:
    d = json.load(f)
for k, v in d.get('results', {}).items():
    for metric, val in v.items():
        if 'exact_match' in metric:
            print(f'    {k}: {val}')
" 2>/dev/null || echo "    (parse error)"
    fi
done
