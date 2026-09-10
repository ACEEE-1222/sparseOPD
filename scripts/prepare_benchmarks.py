"""Download the three held-out benchmark sets and format generation inputs."""
import argparse
import json
from pathlib import Path

from sparse_opd.data import write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["aime", "hmmt", "livecodebench"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    rows = []
    if args.benchmark in {"aime", "hmmt"}:
        from datasets import load_dataset
        name = "aime_2026" if args.benchmark == "aime" else "hmmt_feb_2026"
        dataset = load_dataset(f"MathArena/{name}", split="train", revision=args.revision)
        for index, row in enumerate(dataset):
            if args.benchmark == "aime":
                prompt = ("Solve the following AIME problem. The final answer is an integer from 0 to 999. "
                          "Put the final answer in \\boxed{}.\n\n"
                          f"Problem:\n{row['problem']}\n\nSolution:")
            else:
                prompt = row["problem"] + "\n\nPut your final answer within \\boxed{}."
            rows.append({"id": f"{name}/{row.get('problem_idx', index)}",
                         "messages": [{"role": "user", "content": prompt}], "answer": str(row["answer"]),
                         "metadata": {"problem_index": index}})
    else:
        from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
        old = load_code_generation_dataset("release_v5")
        seen = {(problem.platform.value, problem.question_id) for problem in old}
        for problem in load_code_generation_dataset("release_v6"):
            if (problem.platform.value, problem.question_id) in seen:
                continue
            prompt = problem.question_content
            if problem.starter_code:
                prompt += "\n\nComplete the following Python code:\n```python\n" + problem.starter_code + "\n```"
            else:
                prompt += "\n\nWrite a Python program that reads from standard input and writes to standard output."
            prompt += "\nReturn the solution in a Python code block."
            rows.append({"id": f"{problem.platform.value}/{problem.question_id}",
                         "messages": [{"role": "user", "content": prompt}],
                         "input_output": json.loads(problem.get_evaluation_sample()["input_output"])})
    write_jsonl(Path(args.output), rows)
    print(f"Prepared {len(rows)} {args.benchmark} problems")


if __name__ == "__main__":
    main()
