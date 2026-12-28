from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from sparse_opd.data import load_config, make_schedule, read_jsonl, write_jsonl


def parser():
    root = argparse.ArgumentParser(description="SparseOPD training and evaluation")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Tokenize JSONL prompts or fixed trajectories")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--tokenizer", required=True)
    prepare.add_argument("--family", choices=["qwen3", "mistral3"], default="qwen3")
    prepare.add_argument("--schedule", action="store_true", help="Build a length-aware visit order")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--batch-size", type=int, default=16)
    for name in ["collect", "evaluate", "train", "run"]:
        sub = commands.add_parser(name)
        sub.add_argument("--config", required=True)
        sub.add_argument("--model", required=True)
        sub.add_argument("--data", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--method", choices=["ce", "fkl", "opd_ce", "opd_fkl", "opd_rkl", "lowp40"])
        if name in {"collect", "evaluate", "run"}:
            sub.add_argument("--tokenizer", required=True)
        if name in {"train", "run"}:
            sub.add_argument("--teacher", required=True)
        if name in {"collect", "evaluate"}:
            sub.add_argument("--dense", action="store_true")
            sub.add_argument("--start", type=int, default=0)
            sub.add_argument("--count", type=int)
        if name == "evaluate":
            sub.add_argument("--benchmark", choices=["aime", "hmmt", "livecodebench"], required=True)
        if name == "train":
            sub.add_argument("--start-step", type=int, default=0)
            sub.add_argument("--end-step", type=int)
            sub.add_argument("--resume")
        if name == "run":
            sub.add_argument("--gpus", type=int, default=1)
            sub.add_argument("--start-round", type=int, default=0)
    score = commands.add_parser("score", help="Grade completions using the benchmark's official evaluator")
    score.add_argument("--benchmark", choices=["aime", "hmmt", "livecodebench"], required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--competition-config", help="MathArena competition YAML")
    score.add_argument("--workers", type=int, default=4)
    return root


def prepare(args):
    from sparse_opd.models.loading import load_tokenizer, encode_prompt
    tokenizer = load_tokenizer(args.tokenizer, args.family)
    rows = []
    for index, row in enumerate(read_jsonl(args.input)):
        encoded = {**row, "id": row.get("id", str(index)), "prompt_ids": encode_prompt(tokenizer, row)}
        if "response" in row:
            encoded["response_ids"] = tokenizer.encode(row["response"], add_special_tokens=False)
        encoded["length"] = len(encoded["prompt_ids"]) + len(encoded.get("response_ids", []))
        rows.append(encoded)
    if args.schedule:
        rows = make_schedule(rows, seed=args.seed, batch_size=args.batch_size)
    write_jsonl(args.output, rows)
    print(f"Prepared {len(rows)} rows")


def collect(args, config):
    import torch
    from sparse_opd.models.loading import load_model, load_tokenizer, encode_prompt
    from sparse_opd.rollout.generation import generate
    # Independent processes shard visits; no gradient/process group is needed.
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = load_model(args.model, attention=None if args.dense else config["attention"],
                       dtype=dtype, device=device, dense_backend=config["dense_backend"])
    tokenizer = load_tokenizer(args.tokenizer, config["family"])
    rows = read_jsonl(args.data)
    rows = rows[args.start:None if args.count is None else args.start + args.count]
    is_eval = args.command == "evaluate"
    protocol = config["evaluation"][args.benchmark] if is_eval else config["rollout"]
    samples = protocol.get("samples", 1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if world > 1:
        output = output.with_name(f"{output.stem}.rank{rank}{output.suffix}")
    with output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            if index % world != rank:
                continue
            prompt = encode_prompt(tokenizer, row)
            for sample in range(samples):
                seed = config["training"]["seed"] + (args.start + index) * 1009 + sample
                result = generate(model, prompt, max_new_tokens=protocol["max_new_tokens"], seed=seed,
                    eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
                    **{key: protocol[key] for key in ["do_sample", "temperature", "top_p", "top_k"]})
                record = {**row, **result, "id": row.get("id", str(args.start + index)),
                          "visit_index": args.start + index,
                          "prompt_ids": prompt, "sample_index": sample, "seed": seed,
                          "max_new_tokens": protocol["max_new_tokens"],
                          "text": tokenizer.decode(result["response_ids"], skip_special_tokens=True)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"rank={rank} visit={args.start + index} sample={sample} tokens={len(result['response_ids'])}", flush=True)


def run(args, config):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = str(Path(args.config).resolve())
    method_args = ["--method", config["method"]]
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}",
                "--module", "sparse_opd"]

    def stage(command):
        subprocess.run(launcher + command + method_args, check=True)

    on_policy = config["method"] not in {"ce", "fkl"}
    interval = config["training"]["refresh_steps"]
    total = config["training"]["steps"]
    batch = config["training"]["global_batch_size"]
    for round_index in range(args.start_round, math_ceil_div(total, interval)):
        start = round_index * interval
        end = min(start + interval, total)
        previous = output / f"checkpoint-{start:06d}"
        policy = args.model if start == 0 else str(previous / "model")
        trajectories = output / f"round-{round_index}.jsonl" if on_policy else Path(args.data)
        if on_policy:
            stage(["collect", "--config", config_path, "--model", policy, "--tokenizer", args.tokenizer,
                   "--data", args.data, "--output", str(trajectories), "--start", str(start * batch),
                   "--count", str((end - start) * batch)])
        if on_policy and args.gpus > 1:
            collected = []
            for rank in range(args.gpus):
                collected.extend(read_jsonl(trajectories.with_name(f"{trajectories.stem}.rank{rank}.jsonl")))
            collected.sort(key=lambda row: row["visit_index"])
            write_jsonl(trajectories, collected)
        command = ["train", "--config", config_path, "--model", args.model, "--teacher", args.teacher,
                   "--data", str(trajectories), "--output", str(output), "--start-step", str(start), "--end-step", str(end)]
        if start:
            command += ["--resume", str(previous)]
        stage(command)


def math_ceil_div(a, b):
    return (a + b - 1) // b


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        return prepare(args)
    if args.command == "score":
        from sparse_opd.evaluation.scoring import score
        return score(args)
    config = load_config(args.config)
    if args.method:
        config["method"] = args.method
    if args.command in {"collect", "evaluate"}:
        return collect(args, config)
    if args.command == "run":
        return run(args, config)
    from sparse_opd.training.engine import train
    train(config, model_path=args.model, teacher_path=args.teacher, data_path=args.data,
          output_dir=args.output, start_step=args.start_step, end_step=args.end_step, resume=args.resume)
