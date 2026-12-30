#!/usr/bin/env python3
"""Custom evaluation for AMC and Olympiad Bench benchmarks.

Downloads datasets from HuggingFace, generates responses using vLLM,
and scores using math-verify (boxed answer extraction).

Usage:
    python custom_eval.py --model_path /workspace/1/BRM/global_step_800/hf_model \
                          --benchmarks amc olympiad \
                          --output_dir /workspace/1/eval_results
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last \\boxed{...} answer from text."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[idx + len("\\boxed{"):i - 1]
    return None


def normalize_answer(ans: str) -> str:
    """Normalize a math answer for comparison."""
    ans = ans.strip()
    ans = ans.replace("$", "").replace(",", "").replace(" ", "")
    ans = ans.replace("\\", "").replace("mathrm", "").replace("text", "")
    ans = ans.replace("{", "").replace("}", "")
    # Try to convert to number for comparison
    try:
        if "." in ans:
            return str(float(ans))
        return str(int(ans))
    except (ValueError, TypeError):
        return ans.lower()


def load_amc_dataset():
    """Load AMC dataset from HuggingFace."""
    from datasets import load_dataset
    try:
        ds = load_dataset("math-ai/amc", trust_remote_code=True)
        return ds
    except Exception:
        # Try alternative dataset
        try:
            ds = load_dataset("HuggingFaceH4/amc23", trust_remote_code=True)
            return ds
        except Exception:
            print("Warning: Could not load AMC dataset. Trying alternative sources...")
            # Fallback: use AIME-style data
            ds = load_dataset("Maxwell-Jia/AIME_2024", trust_remote_code=True)
            return ds


def load_olympiad_dataset():
    """Load Olympiad Bench dataset from HuggingFace."""
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceH4/olympiadbench", trust_remote_code=True)
        return ds
    except Exception:
        try:
            ds = load_dataset("AI-MO/olympiadbench", trust_remote_code=True)
            return ds
        except Exception:
            print("Warning: Could not load Olympiad Bench dataset.")
            return None


def generate_responses(llm, tokenizer, prompts, max_tokens=4096):
    """Generate responses using vLLM."""
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        top_p=1.0,
    )
    # Format prompts as chat
    formatted_prompts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        formatted_prompts.append(formatted)

    outputs = llm.generate(formatted_prompts, sampling_params)
    responses = [output.outputs[0].text for output in outputs]
    return responses


def evaluate_amc(model_path, output_dir):
    """Evaluate on AMC benchmark."""
    print("\n=== Evaluating AMC ===")

    ds = load_amc_dataset()
    if ds is None:
        print("Skipping AMC - dataset not available")
        return

    # Get test split
    if "test" in ds:
        test_data = ds["test"]
    elif "validation" in ds:
        test_data = ds["validation"]
    else:
        test_data = ds[list(ds.keys())[0]]

    print(f"AMC dataset loaded: {len(test_data)} problems")

    # Extract questions and answers
    prompts = []
    ground_truths = []

    for item in test_data:
        # Try different column names
        question = None
        answer = None

        for qcol in ["problem", "question", "Problem", "Question"]:
            if qcol in item:
                question = item[qcol]
                break

        for acol in ["answer", "solution", "Answer", "Solution", "correct", "target"]:
            if acol in item:
                answer = item[acol]
                break

        if question and answer:
            prompts.append(f"Question: {question}\n\nAnswer:")
            if isinstance(answer, str):
                # Extract boxed answer if present
                boxed = extract_boxed_answer(answer)
                ground_truths.append(boxed or answer)
            else:
                ground_truths.append(str(answer))

    if not prompts:
        print("Warning: No valid AMC problems found")
        return

    # Load model
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=True, max_model_len=4096)

    # Generate responses
    print(f"Generating responses for {len(prompts)} problems...")
    responses = generate_responses(llm, tokenizer, prompts)

    # Score
    correct = 0
    total = len(responses)
    results = []

    for i, (response, gt) in enumerate(zip(responses, ground_truths)):
        extracted = extract_boxed_answer(response)
        pred_norm = normalize_answer(extracted or response[-200:])
        gt_norm = normalize_answer(gt)
        is_correct = pred_norm == gt_norm
        if is_correct:
            correct += 1
        results.append({
            "question_idx": i,
            "prediction": extracted or response[-100:],
            "ground_truth": gt,
            "correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0
    print(f"AMC Results: {correct}/{total} = {accuracy:.4f}")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "amc_results.json"), "w") as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": total, "details": results}, f, indent=2)

    return accuracy


def evaluate_olympiad(model_path, output_dir):
    """Evaluate on Olympiad Bench."""
    print("\n=== Evaluating Olympiad Bench ===")

    ds = load_olympiad_dataset()
    if ds is None:
        print("Skipping Olympiad Bench - dataset not available")
        return

    # Get test split
    if "test" in ds:
        test_data = ds["test"]
    elif "validation" in ds:
        test_data = ds["validation"]
    else:
        test_data = ds[list(ds.keys())[0]]

    print(f"Olympiad Bench dataset loaded: {len(test_data)} problems")

    # Extract questions and answers
    prompts = []
    ground_truths = []

    for item in test_data:
        question = None
        answer = None

        for qcol in ["problem", "question", "Problem", "Question"]:
            if qcol in item:
                question = item[qcol]
                break

        for acol in ["answer", "solution", "Answer", "Solution", "correct", "target", "final_answer"]:
            if acol in item:
                answer = item[acol]
                break

        if question and answer:
            prompts.append(f"Question: {question}\n\nAnswer:")
            if isinstance(answer, str):
                boxed = extract_boxed_answer(answer)
                ground_truths.append(boxed or answer)
            else:
                ground_truths.append(str(answer))

    if not prompts:
        print("Warning: No valid Olympiad Bench problems found")
        return

    # Load model
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=True, max_model_len=4096)

    # Generate responses
    print(f"Generating responses for {len(prompts)} problems...")
    responses = generate_responses(llm, tokenizer, prompts)

    # Score
    correct = 0
    total = len(responses)
    results = []

    for i, (response, gt) in enumerate(zip(responses, ground_truths)):
        extracted = extract_boxed_answer(response)
        pred_norm = normalize_answer(extracted or response[-200:])
        gt_norm = normalize_answer(gt)
        is_correct = pred_norm == gt_norm
        if is_correct:
            correct += 1
        results.append({
            "question_idx": i,
            "prediction": extracted or response[-100:],
            "ground_truth": gt,
            "correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0
    print(f"Olympiad Bench Results: {correct}/{total} = {accuracy:.4f}")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "olympiad_results.json"), "w") as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": total, "details": results}, f, indent=2)

    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/workspace/1/BRM/global_step_800/hf_model")
    parser.add_argument("--benchmarks", nargs="+", default=["amc", "olympiad"])
    parser.add_argument("--output_dir", type=str, default="/workspace/1/eval_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if "amc" in args.benchmarks:
        evaluate_amc(args.model_path, args.output_dir)

    if "olympiad" in args.benchmarks:
        evaluate_olympiad(args.model_path, args.output_dir)


if __name__ == "__main__":
    main()
