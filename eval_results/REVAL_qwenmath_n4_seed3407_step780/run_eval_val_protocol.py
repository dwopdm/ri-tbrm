#!/usr/bin/env python3
"""Evaluate a checkpoint on AIME datasets using the val protocol from
examples/tbrm_trainer/run_reval_qwenmath.sh:

  - prompt formatting: same parquet prompts + tokenizer chat template
    (single_turn agent loop / ContinuousTokenBuilder)
  - sampling: temperature=0.6, top_p=0.95, top_k=-1, n=32,
    max_tokens=3072, repetition_penalty=1.0
  - scoring: verl default_compute_score (math_dapo) == DAPORewardManager
  - metrics: verl process_validation_metrics (mean@32, best@32, maj@32, ...)
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from verl.trainer.ppo.metric_utils import process_validation_metrics
from verl.utils.reward_score import default_compute_score
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.tokenizer.chat_template import apply_chat_template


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
    if len(token_ids) > max_prompt_length:
        token_ids = token_ids[-max_prompt_length:]
    return token_ids


def flatten_val_metrics(data_src2var2metric2val):
    """Same flattening as trainer_base._val_metrics_update."""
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


def evaluate_dataset(llm, tokenizer, name, data_path, args, out_dir):
    print(f"\n{'=' * 70}\nEvaluating {name}: {data_path}\n{'=' * 70}", flush=True)
    df = pd.read_parquet(data_path)
    n_problems = len(df)
    print(f"Loaded {n_problems} problems", flush=True)

    prompts = []
    data_sources = []
    ground_truths = []
    uids = []
    extra_infos = []
    prompt_lens = []
    for i, row in df.iterrows():
        prompt_ids = build_prompt_ids(tokenizer, row["prompt"], args.max_prompt_length)
        prompts.append({"prompt_token_ids": prompt_ids})
        prompt_lens.append(len(prompt_ids))
        data_sources.append(row["data_source"])
        ground_truths.append(str(row["reward_model"]["ground_truth"]))
        uids.append(f"idx{i}")
        extra_infos.append(dict(row.get("extra_info", {})))
    print(
        f"prompt tokens: min={min(prompt_lens)} max={max(prompt_lens)} mean={np.mean(prompt_lens):.1f}",
        flush=True,
    )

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
    print(f"Generation finished in {gen_time:.1f}s", flush=True)

    sample_data_sources = []
    sample_uids = []
    scores, accs, preds = [], [], []
    per_problem_correct = []
    per_problem_accs = []
    sample_acc_mat = np.zeros((n_problems, args.n), dtype=np.float64)
    resp_lens = []
    finish_reasons = defaultdict(int)

    gen_path = os.path.join(out_dir, f"{name}_generations.jsonl")
    with open(gen_path, "w") as f:
        for pi, out in enumerate(outputs):
            if not out.finished:
                print(f"WARNING: prompt {pi} not finished", flush=True)
            assert len(out.outputs) == args.n, f"expected {args.n} outputs, got {len(out.outputs)}"
            p_correct = 0
            for si, comp in enumerate(out.outputs):
                token_ids = comp.token_ids
                response = tokenizer.decode(token_ids, skip_special_tokens=True)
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
                resp_lens.append(len(token_ids))
                finish_reasons[comp.finish_reason] += 1
                if acc:
                    p_correct += 1
                f.write(
                    json.dumps(
                        {
                            "problem_idx": pi,
                            "sample_idx": si,
                            "data_source": data_sources[pi],
                            "ground_truth": ground_truths[pi],
                            "score": score,
                            "acc": acc,
                            "pred": pred,
                            "response_length": len(token_ids),
                            "finish_reason": comp.finish_reason,
                            "response": response,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            per_problem_correct.append(p_correct)
            per_problem_accs.append(p_correct / args.n)
            print(
                f"  problem {pi:2d}: {p_correct:2d}/{args.n} = {p_correct / args.n:.3f} "
                f"(gt={ground_truths[pi]})",
                flush=True,
            )

    avg_accuracy = float(np.mean(scores))
    avg_acc = float(np.mean(accs))
    pass_at_n = float(np.mean([c > 0 for c in per_problem_correct]))
    per_problem_mean = [float(x) for x in np.mean(sample_acc_mat, axis=1)]
    per_problem_std = [float(x) for x in np.std(sample_acc_mat, axis=1)]
    sample_accuracies = [float(x) for x in np.mean(sample_acc_mat, axis=0)]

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
        "per_problem_mean": per_problem_mean,
        "per_problem_std": per_problem_std,
        "sample_accuracies": sample_accuracies,
        "response_length_mean": float(np.mean(resp_lens)),
        "response_length_max": int(np.max(resp_lens)),
        "finish_reasons": dict(finish_reasons),
        "metrics": metrics,
        "process_validation_metrics": {
            ds: {var: dict(m2v) for var, m2v in var2m.items()}
            for ds, var2m in data_src2var2metric2val.items()
        },
    }
    res_path = os.path.join(out_dir, f"{name}_results.json")
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n{name}: mean@{args.n} = {avg_acc * 100:.4f}% (avg_accuracy={avg_accuracy * 100:.4f}%), "
          f"pass@{args.n} = {pass_at_n * 100:.4f}%", flush=True)
    for k, v in sorted(metrics.items()):
        if k.startswith("val-core/"):
            print(f"  {k}: {v:.6f}", flush=True)
    print(f"Saved results to {res_path}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="name=parquet_path pairs",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--max_num_batched_tokens", type=int, default=5120)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    print(f"Loading model with vLLM: {args.model_path}", flush=True)
    llm = LLM(
        model=args.model_path,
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

    summary = {}
    for spec in args.datasets:
        name, path = spec.split("=", 1)
        res = evaluate_dataset(llm, tokenizer, name, path, args, args.output_dir)
        summary[name] = {
            "metrics": res["metrics"],
            "avg_accuracy": res["avg_accuracy"],
            "pass_at_32": res["pass_at_32"],
            "num_problems": res["num_problems"],
            "num_samples": res["num_samples"],
        }
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
