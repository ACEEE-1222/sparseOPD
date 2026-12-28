"""Build the shared fixed-trajectory and on-policy prompt inputs."""
import argparse
import random
from pathlib import Path

from sparse_opd.data import read_jsonl, write_jsonl, make_schedule
from sparse_opd.models.loading import encode_prompt, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["reasoning", "replay", "code", "tokenizer", "output"]:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--family", choices=["qwen3", "mistral3"], default="qwen3")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.tokenizer, args.family)
    visits = []
    counts = {"reasoning": 1404, "replay": 420, "code": 1376}
    for source, count in counts.items():
        candidates = read_jsonl(getattr(args, source))
        if source == "code":
            candidates = [row for row in candidates if row.get("correct") is True and row.get("hit_cap") is False]
        if len(candidates) < count:
            raise ValueError(f"{source} needs {count} complete trajectories; got {len(candidates)}")
        selected = random.Random(args.seed).sample(candidates, count)
        for row in selected:
            prompt = encode_prompt(tokenizer, row)
            response = row.get("response_ids")
            if response is None:
                response = tokenizer.encode(row["response"], add_special_tokens=False)
            visits.append({**row, "source": source, "prompt_ids": prompt, "response_ids": response,
                           "length": len(prompt) + len(response)})
    visits = make_schedule(visits, seed=args.seed)
    output = Path(args.output)
    write_jsonl(output / "fixed.jsonl", visits)
    write_jsonl(output / "prompts.jsonl", [
        {key: value for key, value in row.items() if key not in
         {"response", "response_ids", "old_model_logprobs", "text", "correct", "hit_cap"}}
        for row in visits])
    totals = {source: sum(len(row["response_ids"]) for row in visits if row["source"] == source) for source in counts}
    total = sum(totals.values())
    print("Response-token mixture:", {source: round(value / total, 4) for source, value in totals.items()})


if __name__ == "__main__":
    main()
