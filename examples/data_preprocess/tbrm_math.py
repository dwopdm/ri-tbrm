import argparse
import fnmatch
import re

from datasets import load_dataset

SYSTEM_PROMPTS = {
    "qwen-math": r"Please reason step by step, and put your final answer within \boxed{}.",
    "r1-zero": """A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within  and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. """,
    "r1-zero-boxed": """A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, with the final answer put in \\boxed{}. i.e., <think> reasoning process here </think> <answer> answer here (with the final answer within \\boxed{}) </answer>. """
}

APPEND_INSTRUCTIONS = {
    "qwen-math": " Let's think step by step and output the final answer within \\boxed{}.",
    "r1-zero": " The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. ",
    "null": "",
}


def map_fn(example, system_prompt, data_source, problem_key, answer_key, instruction_following, style):
    return {
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{example[problem_key]}{instruction_following}"},
        ],
        "reward_model": {"ground_truth": example[answer_key], "style": style},
    } | ({} if data_source is None else {"data_source": data_source})


def match_pattern(value, pattern):
    """Match a value against a shell-style pattern."""
    return fnmatch.fnmatch(str(value), pattern)


def parse_filter(filter_str):
    """Parse a filter string into a callable filter function."""
    if not filter_str:
        return lambda x: True

    # Replace column:pattern with a function call
    pattern_re = re.compile(r"(\w+):([^&|()]+)")

    def repl(match):
        column, pattern = match.groups()
        # Escape the pattern for use in a string literal
        pattern_esc = pattern.replace("\\", "\\\\").replace('"', '\\"')
        return f'match_pattern(row.get("{column}", ""), "{pattern_esc}")'

    # Replace conditions with function calls
    filter_expr = pattern_re.sub(repl, filter_str)

    # Replace operators
    filter_expr = filter_expr.replace("&", " and ").replace("|", " or ")

    # Construct the filter function
    def filter_fn(row):
        try:
            # Evaluate the expression with the row in context
            return eval(filter_expr, {"match_pattern": match_pattern, "row": row})
        except Exception as e:
            print(f"Error evaluating filter: {e}")
            return False

    return filter_fn


def main():
    parser = argparse.ArgumentParser(description="Process dataset from a Hugging Face repository.")
    parser.add_argument("--hf_repo_id", required=True, help="The Hugging Face repository id.")
    parser.add_argument("--split", default="train", help="Dataset split (default: train).")
    parser.add_argument("--system_prompt", default="qwen-math", help="System prompt to include.")
    parser.add_argument("--append_instruction", default="qwen-math", help="Instruction to append to the prompt.")
    parser.add_argument("--data_source", default=None, help="Data source to be used.")
    parser.add_argument("--output_path", required=True, help="Output path for the parquet file.")
    parser.add_argument("--problem_key", default="problem", help="Key for the problem text (default: problem).")
    parser.add_argument("--answer_key", default="answer", help="Key for the answer text (default: answer).")
    parser.add_argument("--gt_style", default="rule", help="Ground truth style (default: rule).")
    parser.add_argument(
        "--filter",
        default=None,
        help="Filter condition in format 'column:pattern' combined with | (OR) and & (AND). "
        "Supports parentheses and bash-like wildcards.",
    )
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the dataset before processing.")

    args = parser.parse_args()

    ds = load_dataset(args.hf_repo_id, split=args.split)

    # Apply filter if provided
    if args.filter:
        filter_fn = parse_filter(args.filter)
        ds = ds.filter(filter_fn)

    # Shuffle the dataset if requested
    if args.shuffle:
        ds = ds.shuffle()

    ds = ds.map(
        lambda ex: map_fn(
            ex,
            SYSTEM_PROMPTS[args.system_prompt],
            args.data_source,
            args.problem_key,
            args.answer_key,
            APPEND_INSTRUCTIONS[args.append_instruction],
            args.gt_style,
        ),
    )
    ds.to_parquet(args.output_path)


if __name__ == "__main__":
    main()
