#!/usr/bin/env bash
# Evaluate Qwen3-4B and qwenmath on multiple benchmarks
# Usage: bash eval_both_models.sh

set -xeuo pipefail

# Activate tbrm conda env
source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

DEVICE=${DEVICE:-cuda}

# Model paths
QWEN3_4B=/workspace/models/Qwen3-4B
QWENMATH=/workspace/models/qwenmath

# Output directories
OUTPUT_QWEN3=/workspace/1/eval_results/Qwen3-4B
OUTPUT_QWENMATH=/workspace/1/eval_results/qwenmath

mkdir -p "$OUTPUT_QWEN3" "$OUTPUT_QWENMATH"

echo "=========================================="
echo "Evaluating Qwen3-4B and qwenmath"
echo "=========================================="

# Function to evaluate a single benchmark
eval_benchmark() {
    local MODEL_PATH=$1
    local OUTPUT_DIR=$2
    local TASK=$3
    local TASK_NAME=$4
    local BATCH_SIZE=${5:-auto}
    
    echo ""
    echo ">>> Evaluating $TASK_NAME on $(basename $MODEL_PATH)"
    lm-eval --model hf \
        --model_args pretrained="$MODEL_PATH",dtype=bfloat16,trust_remote_code=True \
        --tasks "$TASK" \
        --batch_size "$BATCH_SIZE" \
        --output_path "$OUTPUT_DIR/$TASK_NAME" \
        --device "$DEVICE" \
        2>&1 | tee "$OUTPUT_DIR/${TASK_NAME}.log"
}

# Function to run all benchmarks for a model
eval_model() {
    local MODEL_PATH=$1
    local OUTPUT_DIR=$2
    local MODEL_NAME=$3
    
    echo ""
    echo "=========================================="
    echo "Evaluating: $MODEL_NAME ($MODEL_PATH)"
    echo "Output dir: $OUTPUT_DIR"
    echo "=========================================="
    
    # 1. AIME 2024
    eval_benchmark "$MODEL_PATH" "$OUTPUT_DIR" "aime24" "aime24" "auto"
    
    # 2. AIME 2025
    eval_benchmark "$MODEL_PATH" "$OUTPUT_DIR" "aime25" "aime25" "auto"
    
    # 3. MATH-500
    eval_benchmark "$MODEL_PATH" "$OUTPUT_DIR" "hendrycks_math500" "math500" "auto"
    
    # 4. GPQA Diamond
    eval_benchmark "$MODEL_PATH" "$OUTPUT_DIR" "gpqa_diamond_generative_n_shot" "gpqa_diamond" "auto"
    
    # 5. Minerva Math 500
    eval_benchmark "$MODEL_PATH" "$OUTPUT_DIR" "minerva_math500" "minerva_math500" "auto"
}

# Evaluate Qwen3-4B
eval_model "$QWEN3_4B" "$OUTPUT_QWEN3" "Qwen3-4B"

# Evaluate qwenmath
eval_model "$QWENMATH" "$OUTPUT_QWENMATH" "qwenmath"

# Generate summary
echo ""
echo "=========================================="
echo "Generating summary..."
echo "=========================================="

python3 << 'EOF'
import json
import os

def extract_accuracy(result_file):
    """Extract exact_match accuracy from lm-eval results.json"""
    if not os.path.exists(result_file):
        return None
    try:
        with open(result_file) as f:
            d = json.load(f)
        for k, v in d.get('results', {}).items():
            for metric, val in v.items():
                if 'exact_match' in metric:
                    return val
    except Exception:
        pass
    return None

models = {
    "Qwen3-4B": "/workspace/1/eval_results/Qwen3-4B",
    "qwenmath": "/workspace/1/eval_results/qwenmath",
}

benchmarks = ["aime24", "aime25", "math500", "gpqa_diamond", "minerva_math500"]
benchmark_display = {
    "aime24": "AIME 2024",
    "aime25": "AIME 2025",
    "math500": "MATH-500",
    "gpqa_diamond": "GPQA Diamond",
    "minerva_math500": "Minerva Math 500",
}

summary = {}
for model_name, output_dir in models.items():
    summary[model_name] = {}
    for bench in benchmarks:
        result_file = os.path.join(output_dir, bench, "results.json")
        acc = extract_accuracy(result_file)
        summary[model_name][bench] = acc

# Print table
print("\n" + "="*70)
print("EVALUATION RESULTS SUMMARY")
print("="*70)
print(f"{'Benchmark':<20} {'Qwen3-4B':<15} {'qwenmath':<15}")
print("-"*70)

for bench in benchmarks:
    qwen3_acc = summary["Qwen3-4B"].get(bench)
    qwenmath_acc = summary["qwenmath"].get(bench)
    qwen3_str = f"{qwen3_acc:.4f}" if qwen3_acc is not None else "N/A"
    qwenmath_str = f"{qwenmath_acc:.4f}" if qwenmath_acc is not None else "N/A"
    print(f"{benchmark_display[bench]:<20} {qwen3_str:<15} {qwenmath_str:<15}")

print("="*70)

# Save summary
summary_path = "/workspace/1/eval_results/comparison_summary.json"
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSummary saved to: {summary_path}")
EOF

echo ""
echo "=========================================="
echo "All evaluations completed!"
echo "=========================================="
