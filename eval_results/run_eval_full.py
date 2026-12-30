#!/usr/bin/env python3
"""Unified evaluation script.

1) AIME24/AIME25 using the same validation protocol as
   examples/tbrm_trainer/run_reval_qwenmath.sh:
     T=0.6, top_p=0.95, top_k=-1, n=32, max_tokens=3072
     chat-template prompt from parquet, math_dapo reward / metrics.

2) AMC23 / MATH500 / MinervaMath / OlympiadBench pass@1:
     greedy (temperature=0), n=1, max_tokens=3072,
     aligned training prompt (eval_data_aligned/*_trainprompt),
     training-order answer extraction + math_verify equivalence.
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from verl.trainer.ppo.metric_utils import process_validation_metrics
from verl.utils.reward_score import default_compute_score, math_dapo
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.tokenizer.chat_template import apply_chat_template

from math_verify.metric import math_metric
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig
from math_verify.errors import TimeoutException

VERIFY_FUNC = math_metric(
    gold_extraction_target=(LatexExtractionConfig(),),
    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
)


def build_prompt_ids(tokenizer, prompt_messages, max_prompt_length):
    if isinstance(prompt_messages, np.ndarray):
        prompt_messages = prompt_messages.tolist()
    prompt_messages = [dict(m) if not isinstance(m, dict) else m for m in prompt_messages]
    token_ids = normalize_token_ids(
        apply_chat_template(
            tokenizer,
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    if max_prompt_length is not None and len(token_ids) > max_prompt_length:
        token_ids = token_ids[-max_prompt_length:]
    return token_ids


def flatten_val_metrics(data_src2var2metric2val):
    metric_dict = {}
    for data_source, var2metric2val in data_src2var2metric2val.items():
        core_var = "acc" if "acc" in var2metric2val else "reward"
        for var_name, metric2val in var2metric2val.items():
            n_max = max(int(name.split("@")[-1].split("/")[0]) for name in metric2val)
            for metric_name, metric_val in metric2val.items():
                if (
                    var_name == core_var
                    and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                    and f"@{n_max}" in metric_name
                ):
                    metric_sec = "val-core"
                else:
                    metric_sec = "val-aux"
                metric_dict[f"{metric_sec}/{data_source}/{var_name}/{metric_name}"] = float(metric_val)
    return metric_dict


def evaluate_aime(llm, tokenizer, name, data_path, args, out_dir):
    print(f"\n{'=' * 70}\n[AIME] Evaluating {name}: {data_path}\n{'=' * 70}", flush=True)
    df = pd.read_parquet(data_path)
    n_problems = len(df)
    prompts, data_sources, ground_truths, uids, extra_infos = [], [], [], [], []
    for i, row in df.iterrows():
        prompt_ids = build_prompt_ids(tokenizer, row["prompt"], args.max_prompt_length)
        prompts.append({"prompt_token_ids": prompt_ids})
        data_sources.append(row["data_source"])
        ground_truths.append(str(row["reward_model"]["ground_truth"]))
        uids.append(f"idx{i}")
        extra_infos.append(dict(row.get("extra_info", {})))

    sampling_params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=1.0,
        max_tokens=args.max_tokens,
    )
    t0 = time.time()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    gen_time = time.time() - t0
    print(f"[AIME] {name} generation finished in {gen_time:.1f}s", flush=True)

    sample_data_sources, sample_uids = [], []
    scores, accs, preds = [], [], []
    per_problem_correct, per_problem_accs = [], []
    sample_acc_mat = np.zeros((n_problems, args.n), dtype=np.float64)
    resp_lens = []

    for pi, out in enumerate(outputs):
        assert len(out.outputs) == args.n, f"expected {args.n} outputs, got {len(out.outputs)}"
        p_correct = 0
        for si, comp in enumerate(out.outputs):
            response = tokenizer.decode(comp.token_ids, skip_special_tokens=True)
            result = default_compute_score(
                data_sources[pi], response, ground_truths[pi], extra_info=extra_infos[pi]
            )
            if isinstance(result, dict):
                score = float(result["score"])
                acc = float(result["acc"])
                pred = result.get("pred")
            else:
                score = float(result)
                acc = score
                pred = None
            sample_data_sources.append(data_sources[pi])
            sample_uids.append(uids[pi])
            scores.append(score)
            accs.append(acc)
            preds.append(pred if pred is not None else "[INVALID]")
            sample_acc_mat[pi, si] = acc
            resp_lens.append(len(comp.token_ids))
            if acc:
                p_correct += 1
        per_problem_correct.append(p_correct)
        per_problem_accs.append(p_correct / args.n)

    avg_acc = float(np.mean(accs))
    pass_at_n = float(np.mean([c > 0 for c in per_problem_correct]))
    data_src2var2metric2val = process_validation_metrics(
        data_sources=sample_data_sources,
        sample_uids=sample_uids,
        infos_dict={"score": scores, "acc": accs, "pred": preds},
        seed=args.seed,
    )
    metrics = flatten_val_metrics(data_src2var2metric2val)
    result = {
        "benchmark": name,
        "dataset_path": data_path,
        "model_path": args.model_path,
        "checkpoint": args.checkpoint,
        "num_problems": n_problems,
        "num_samples": args.n,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "generation_time_s": gen_time,
        "avg_accuracy": avg_acc,
        "pass_at_32": pass_at_n,
        "per_problem_correct": per_problem_correct,
        "per_problem_mean": [float(x) for x in np.mean(sample_acc_mat, axis=1)],
        "sample_accuracies": [float(x) for x in np.mean(sample_acc_mat, axis=0)],
        "response_length_mean": float(np.mean(resp_lens)),
        "response_length_max": int(np.max(resp_lens)),
        "metrics": metrics,
    }
    res_path = os.path.join(out_dir, f"{name}_results.json")
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(
        f"[AIME] {name}: mean@{args.n} = {avg_acc * 100:.4f}% pass@{args.n} = {pass_at_n * 100:.4f}%",
        flush=True,
    )
    return result


def extract_training_answer(text: str) -> str:
    tail = text[-300:]
    matches = re.findall(r"(?i)Answer\s*:\s*([^\n]+)", tail)
    if matches:
        return matches[-1].strip()
    boxed_tail = tail[-100:]
    boxed = math_dapo.last_boxed_only_string(boxed_tail)
    if boxed is not None:
        return math_dapo.remove_boxed(boxed)
    return ""


def compute_pass1_score(model_output: str, ground_truth: str) -> float:
    pred = extract_training_answer(model_output)
    if not pred:
        return 0.0
    try:
        ground_truth_boxed = "\\boxed{" + ground_truth + "}"
        ret_score, _ = VERIFY_FUNC([ground_truth_boxed], [pred])
        return float(ret_score)
    except (TimeoutException, Exception):
        return 0.0


def evaluate_pass1(llm, tokenizer, data_path, args, out_dir):
    print(f"\n{'=' * 70}\n[PASS@1] Evaluating: {data_path}\n{'=' * 70}", flush=True)
    df = pd.read_parquet(data_path)
    benchmarks = df["benchmark"].tolist()
    prompts = []
    prompt_lens = []
    for msgs in df["prompt"]:
        ids = build_prompt_ids(tokenizer, msgs, args.pass1_max_prompt_length)
        prompts.append({"prompt_token_ids": ids})
        prompt_lens.append(len(ids))
    gts = [str(x["ground_truth"]) for x in df["reward_model"]]
    print(
        f"[PASS@1] {len(prompts)} problems, prompt tokens min={min(prompt_lens)} "
        f"max={max(prompt_lens)} mean={np.mean(prompt_lens):.1f}",
        flush=True,
    )

    sampling_params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        max_tokens=args.max_tokens,
    )
    t0 = time.time()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    gen_time = time.time() - t0
    print(f"[PASS@1] generation finished in {gen_time:.1f}s", flush=True)

    by_bench = defaultdict(list)
    correct_by_bench = defaultdict(int)
    total_by_bench = defaultdict(int)
    details_path = os.path.join(out_dir, "pass1_details.jsonl")
    with open(details_path, "w") as f:
        for i, out in enumerate(outputs):
            comp = out.outputs[0]
            response = tokenizer.decode(comp.token_ids, skip_special_tokens=True)
            score = compute_pass1_score(response, gts[i])
            bench = benchmarks[i]
            by_bench[bench].append(score)
            total_by_bench[bench] += 1
            correct_by_bench[bench] += int(score)
            f.write(
                json.dumps(
                    {
                        "benchmark": bench,
                        "idx": i,
                        "ground_truth": gts[i],
                        "score": score,
                        "response_length": len(comp.token_ids),
                        "response": response,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    result = {}
    for bench in sorted(by_bench):
        scores = by_bench[bench]
        result[bench] = {
            "mean": float(np.mean(scores)),
            "correct": int(correct_by_bench[bench]),
            "total": int(total_by_bench[bench]),
        }
        print(
            f"[PASS@1] {bench}: mean = {result[bench]['mean'] * 100:.4f}% "
            f"({result[bench]['correct']}/{result[bench]['total']})",
            flush=True,
        )
    res_path = os.path.join(out_dir, "pass1_results.json")
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--tokenizer_path", default=None)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--aime_mode", choices=["auto", "force", "skip"], default="auto")
    parser.add_argument("--aime24_path", default="/workspace/test.parquet")
    parser.add_argument(
        "--aime25_path",
        default="/workspace/1/eval_results/REVAL_qwenmath_n4_seed3407_step780/aime25_test.parquet",
    )
    parser.add_argument(
        "--pass1_data",
        default="/workspace/1/eval_results/pass1_benchmarks_trainprompt.parquet",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--pass1_max_prompt_length", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--max_num_batched_tokens", type=int, default=5120)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--skip_pass1", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    aime_existing = all(
        os.path.exists(os.path.join(args.output_dir, f"{name}_results.json"))
        for name in ("aime2024", "aime2025")
    )
    run_aime = args.aime_mode == "force" or (args.aime_mode == "auto" and not aime_existing)
    run_pass1 = (not args.skip_pass1) and bool(args.pass1_data)

    tokenizer_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    need_aime = run_aime
    need_pass1 = run_pass1
    if not need_aime and not need_pass1:
        print("Nothing to do.")
        return

    print(f"[LLM] Loading model: {args.model_path} (seed={args.seed})", flush=True)
    llm = LLM(
        model=args.model_path,
        tokenizer=tokenizer_path,
        dtype="bfloat16",
        trust_remote_code=True,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        disable_log_stats=True,
    )

    if need_aime:
        evaluate_aime(llm, tokenizer, "aime2024", args.aime24_path, args, args.output_dir)
        evaluate_aime(llm, tokenizer, "aime2025", args.aime25_path, args, args.output_dir)

    if need_pass1:
        evaluate_pass1(llm, tokenizer, args.pass1_data, args, args.output_dir)


if __name__ == "__main__":
    main()
