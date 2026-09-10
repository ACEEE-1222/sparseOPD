"""Adapters for MathArena and LiveCodeBench's official local graders."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from sparse_opd.data import read_jsonl, write_jsonl


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["id"])].append(row)
    if not rows:
        raise ValueError("No predictions to score")
    samples = {len(group) for group in grouped.values()}
    if len(samples) != 1:
        raise ValueError("All problems must have the same number of samples")
    n = samples.pop()
    return {"problems": len(grouped), "samples_per_problem": n,
            f"mean@{n}": 100 * sum(bool(row["correct"]) for row in rows) / len(rows),
            f"pass@{n}": 100 * sum(any(row["correct"] for row in group) for group in grouped.values()) / len(grouped),
            "hit_cap": 100 * sum(bool(row["hit_cap"]) for row in rows) / len(rows)}


def score(args):
    rows = read_jsonl(args.input)
    if args.benchmark in {"aime", "hmmt"}:
        import yaml
        from matharena.grader import extract_and_grade
        if not args.competition_config:
            raise ValueError("MathArena grading needs --competition-config")
        config = yaml.safe_load(Path(args.competition_config).read_text())
        for row in rows:
            answer, correct, _ = extract_and_grade(
                [{"role": "assistant", "content": row["text"]}], len(row["response_ids"]),
                str(row["answer"]), config, problem=row.get("metadata", {}), debug_info=str(row["id"]))
            row.update(correct=bool(correct), extracted_answer=str(answer))
    else:
        from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
        samples, completions = [], []
        for row in rows:
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", row["text"], re.DOTALL)
            completions.append([blocks[-1].strip() if blocks else row["text"].strip()])
            samples.append({"input_output": json.dumps(row["input_output"])})
        _, results, _ = codegen_metrics(samples, completions, k_list=[1], num_process_evaluate=args.workers)
        for index, row in enumerate(rows):
            values = results[index][0]
            row["correct"] = bool(values) and all(value is True or value == 1 for value in values)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "scores.jsonl", rows)
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
