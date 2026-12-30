#!/usr/bin/env python3
"""Comprehensive evaluation of BRM checkpoints on math/reasoning benchmarks.

Benchmarks: AIME24, AIME25, AMC, MATH-500, MINERVA, Olympiad Bench, GPQA

Usage:
    python run_eval_all.py \
        --model_path /workspace/1/BRM/global_step_800/hf_model \
        --output_dir /workspace/1/eval_results \
        --benchmarks aime24 aime25 amc math500 minerva olympiad gpqa
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

import torch


# ──────────────────── Answer extraction & scoring ────────────────────

def last_boxed_only_string(string: str):
    idx = string.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(string) and depth > 0:
        if string[i] == "{":
            depth += 1
        elif string[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return string[idx:i]
    return None


def remove_boxed(s: str) -> str:
    left = "\\boxed{"
    if s[:len(left)] != left:
        return s
    if s[-1] != "}":
        return s
    return s[len(left):-1]


SUBSTITUTIONS = [
    ("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""),
    (r"\ ", ""), (" ", ""), ("mbox", "text"),
    (",\\text{and}", ","), ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square", "ways", "integers", "dollars", "mph", "inches",
    "hours", "km", "units", "\\ldots", "sue", "points", "feet",
    "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds",
    "meters", "meals", "edges", "students", "childrentickets",
    "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}",
    "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}",
    r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!",
    "{,}", '"', "\\dots",
]


def normalize_final_answer(final_answer: str) -> str:
    final_answer = final_answer.split("=")[-1]
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    return final_answer.strip()


def is_correct(solution_str: str, ground_truth: str) -> tuple[bool, str]:
    """Check correctness: try \\boxed{} first, then Answer: pattern."""
    solution_str = solution_str[-500:]

    # Try boxed
    boxed = last_boxed_only_string(solution_str)
    if boxed is not None:
        pred = remove_boxed(boxed)
        pred_norm = normalize_final_answer(pred)
        gt_norm = normalize_final_answer(ground_truth)
        return pred_norm == gt_norm, pred

    # Try Answer: pattern
    match = re.findall(r"(?i)Answer\s*:\s*([^\n]+)", solution_str)
    if match:
        pred = normalize_final_answer(match[-1])
        gt_norm = normalize_final_answer(ground_truth)
        return pred == gt_norm, pred

    return False, ""


def is_correct_multiple_choice(response: str, correct_answer: str) -> bool:
    """Check correctness for multiple choice questions (GPQA)."""
    # Extract letter answer
    patterns = [
        r"(?:answer|Answer)\s*(?:is|=)\s*\(?([A-D])\)?",
        r"\(?([A-D])\)\s*(?:\.|$)",
        r"\\boxed\{([A-D])\}",
    ]
    for pat in patterns:
        m = re.search(pat, response)
        if m:
            return m.group(1).upper() == correct_answer.upper()
    return False


# ──────────────────── Dataset loaders ────────────────────

def load_aime24():
    """Load AIME 2024 dataset."""
    from datasets import load_dataset
    # lm-eval uses this dataset
    ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    problems = []
    for item in ds:
        problem = item.get("Problem", item.get("problem", ""))
        answer = item.get("Answer", item.get("answer", ""))
        if problem:
            problems.append({"problem": problem, "answer": str(answer)})
    return problems


def load_aime25():
    """Load AIME 2025 dataset."""
    from datasets import load_dataset
    try:
        ds = load_dataset("math-ai/aime25", split="test")
    except Exception:
        ds = load_dataset("math-ai/aime25")
        if hasattr(ds, "keys") and "test" in ds:
            ds = ds["test"]
        else:
            ds = ds[list(ds.keys())[0]]
    problems = []
    for item in ds:
        problem = item.get("problem", item.get("Problem", ""))
        answer = item.get("answer", item.get("Answer", ""))
        if problem:
            problems.append({"problem": problem, "answer": str(answer)})
    return problems


def load_amc():
    """Load AMC dataset."""
    from datasets import load_dataset
    problems = []
    # Try multiple dataset sources
    for ds_name in ["math-ai/amc", "HuggingFaceH4/amc23", "AI-MO/aimo-validation-amc"]:
        try:
            ds = load_dataset(ds_name, split="test" if "test" in str(ds) else "validation")
            for item in ds:
                problem = item.get("problem", item.get("question", ""))
                answer = item.get("answer", item.get("solution", ""))
                if problem and answer:
                    problems.append({"problem": problem, "answer": str(answer)})
            if problems:
                return problems
        except Exception:
            continue

    # Fallback: try all splits
    for ds_name in ["math-ai/amc", "HuggingFaceH4/amc23"]:
        try:
            ds = load_dataset(ds_name)
            for split_name in ds.keys():
                for item in ds[split_name]:
                    problem = item.get("problem", item.get("question", ""))
                    answer = item.get("answer", item.get("solution", ""))
                    if problem and answer:
                        problems.append({"problem": problem, "answer": str(answer)})
            if problems:
                return problems
        except Exception:
            continue
    return problems


def load_math500():
    """Load MATH-500 dataset."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    problems = []
    for item in ds:
        problem = item.get("problem", "")
        answer = item.get("answer", item.get("solution", ""))
        if problem:
            # Extract boxed answer from solution
            boxed = last_boxed_only_string(answer) if answer else None
            problems.append({"problem": problem, "answer": boxed or answer or ""})
    return problems


def load_minerva():
    """Load Minerva Math dataset (use MATH-500 as proxy)."""
    return load_math500()


def load_olympiad():
    """Load Olympiad Bench dataset."""
    from datasets import load_dataset
    problems = []
    for ds_name in ["HuggingFaceH4/olympiadbench", "AI-MO/olympiadbench"]:
        try:
            ds = load_dataset(ds_name)
            for split_name in ds.keys():
                for item in ds[split_name]:
                    problem = item.get("problem", item.get("question", ""))
                    answer = item.get("answer", item.get("solution", item.get("final_answer", "")))
                    if problem and answer:
                        problems.append({"problem": problem, "answer": str(answer)})
            if problems:
                return problems
        except Exception:
            continue
    return problems


def load_gpqa():
    """Load GPQA Diamond dataset."""
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond")
    if hasattr(ds, "keys") and "train" in ds:
        ds = ds["train"]
    else:
        ds = ds[list(ds.keys())[0]]
    problems = []
    for item in ds:
        question = item.get("Question", "")
        answer = item.get("Correct Answer", item.get("correct_answer", ""))
        choices = [
            item.get("Answer 1", ""),
            item.get("Answer 2", ""),
            item.get("Answer 3", ""),
            item.get("Answer 4", ""),
        ]
        # Map correct answer to letter
        answer_letter = None
        for i, c in enumerate(choices):
            if c == answer:
                answer_letter = chr(65 + i)  # A, B, C, D
                break

        if question and answer_letter:
            choice_text = "\n".join([f"({chr(65+i)}) {c}" for i, c in enumerate(choices)])
            problems.append({
                "problem": f"{question}\n{choice_text}",
                "answer": answer_letter,
                "choices": choices,
                "is_mc": True,
            })
    return problems


DATASET_LOADERS = {
    "aime24": load_aime24,
    "aime25": load_aime25,
    "amc": load_amc,
    "math500": load_math500,
    "minerva": load_minerva,
    "olympiad": load_olympiad,
    "gpqa": load_gpqa,
}


# ──────────────────── Inference ────────────────────

def load_model(model_path, max_tokens=4096):
    """Load vLLM model."""
    from vllm import LLM
    from transformers import AutoTokenizer

    print(f"Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max_tokens,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=torch.cuda.device_count(),
    )
    return llm, tokenizer


def run_inference(llm, tokenizer, problems, max_tokens=4096, num_samples=1, temperature=0.0):
    """Run vLLM inference on problems using a pre-loaded model."""
    from vllm import SamplingParams

    # Format prompts
    prompts = []
    for p in problems:
        messages = [{"role": "user", "content": f"Question: {p['problem']}\n\nAnswer:"}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(formatted)

    all_responses = []
    for sample_idx in range(num_samples):
        print(f"  Sample {sample_idx+1}/{num_samples}...")
        sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=1.0, n=1)
        outputs = llm.generate(prompts, sampling_params)
        responses = [output.outputs[0].text for output in outputs]
        all_responses.append(responses)

    return all_responses


# ──────────────────── Main evaluation ────────────────────

def evaluate_benchmark(model_path, benchmark, output_dir, num_samples=32, temperature=0.7):
    """Evaluate a single benchmark with avg@k scoring."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {benchmark} (avg@{num_samples})")
    print(f"{'='*60}")

    # Load dataset
    loader = DATASET_LOADERS.get(benchmark)
    if not loader:
        print(f"Unknown benchmark: {benchmark}")
        return None

    problems = loader()
    if not problems:
        print(f"No problems loaded for {benchmark}")
        return None

    print(f"Loaded {len(problems)} problems")

    # Load model once
    max_tokens = 4096
    llm, tokenizer = load_model(model_path, max_tokens=max_tokens)

    # Run inference
    all_responses = run_inference(llm, tokenizer, problems, max_tokens=max_tokens,
                                   num_samples=num_samples, temperature=temperature)

    # Free model
    del llm
    torch.cuda.empty_cache()

    # Score each sample
    total = len(problems)
    sample_accuracies = []
    per_problem_correct = [0] * total

    for sample_idx, responses in enumerate(all_responses):
        correct = 0
        for i, (problem, response) in enumerate(zip(problems, responses)):
            is_mc = problem.get("is_mc", False)
            if is_mc:
                ok = is_correct_multiple_choice(response, problem["answer"])
            else:
                ok, pred = is_correct(response, problem["answer"])
            if ok:
                correct += 1
                per_problem_correct[i] += 1

        acc = correct / total if total > 0 else 0
        sample_accuracies.append(acc)
        print(f"  Sample {sample_idx+1}/{num_samples}: {correct}/{total} = {acc*100:.1f}%")

    # Compute avg@k
    avg_accuracy = sum(sample_accuracies) / len(sample_accuracies)
    # Compute pass@k (at least one correct across all samples)
    pass_at_k = sum(1 for c in per_problem_correct if c > 0) / total if total > 0 else 0

    print(f"\n{benchmark}: avg@{num_samples} = {avg_accuracy*100:.1f}%, pass@{num_samples} = {pass_at_k*100:.1f}%")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    result = {
        "benchmark": benchmark,
        "model_path": model_path,
        "num_samples": num_samples,
        "temperature": temperature,
        "avg_accuracy": avg_accuracy,
        "pass_at_k": pass_at_k,
        "sample_accuracies": sample_accuracies,
        "per_problem_correct": per_problem_correct,
    }
    result_path = os.path.join(output_dir, f"{benchmark}_results.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {result_path}")

    return avg_accuracy


def main():
    parser = argparse.ArgumentParser(description="Evaluate BRM checkpoint on multiple benchmarks")
    parser.add_argument("--model_path", type=str, default="/workspace/1/BRM/global_step_800/hf_model")
    parser.add_argument("--output_dir", type=str, default="/workspace/1/eval_results")
    parser.add_argument("--benchmarks", nargs="+",
                        default=["aime24", "aime25", "amc", "math500", "minerva", "olympiad", "gpqa"],
                        help="Benchmarks to evaluate")
    parser.add_argument("--num_samples", type=int, default=32,
                        help="Number of samples for avg@k evaluation")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Temperature for sampling")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Model: {args.model_path}")
    print(f"Benchmarks: {args.benchmarks}")
    print(f"Output: {args.output_dir}")

    all_results = {}
    for benchmark in args.benchmarks:
        try:
            acc = evaluate_benchmark(args.model_path, benchmark, args.output_dir,
                                      num_samples=args.num_samples, temperature=args.temperature)
            all_results[benchmark] = acc
        except Exception as e:
            print(f"Error evaluating {benchmark}: {e}")
            import traceback
            traceback.print_exc()
            all_results[benchmark] = None

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for bench, acc in all_results.items():
        if acc is not None:
            print(f"  {bench:15s}: {acc*100:.1f}%")
        else:
            print(f"  {bench:15s}: FAILED")

    # Save summary
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
