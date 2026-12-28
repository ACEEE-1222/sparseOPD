from __future__ import annotations

import math
from typing import Any, Sequence

def detect_exact_periodic_loop(
    token_ids: Sequence[int],
    *,
    minimum_generated_tokens: int = 512,
    minimum_repeated_tokens: int = 256,
    minimum_cycles: int = 8,
    maximum_period: int = 64,
) -> dict[str, Any] | None:
    """Return the earliest conservative exact-period loop in a generation."""

    if minimum_generated_tokens <= 0:
        raise ValueError("minimum_generated_tokens must be positive")
    if minimum_repeated_tokens <= 0:
        raise ValueError("minimum_repeated_tokens must be positive")
    if minimum_cycles < 3:
        raise ValueError("minimum_cycles must be at least 3")
    if maximum_period <= 0:
        raise ValueError("maximum_period must be positive")
    total = len(token_ids)
    best: dict[str, Any] | None = None
    for period in range(1, maximum_period + 1):
        verification_tokens = max(minimum_repeated_tokens, minimum_cycles * period)
        required_equalities = verification_tokens - period
        run = 0
        for index in range(period, total):
            if token_ids[index] == token_ids[index - period]:
                run += 1
            else:
                run = 0
            detected_at = index + 1
            if run < required_equalities or detected_at < minimum_generated_tokens:
                continue
            onset = detected_at - run - period
            evidence = {
                "schema_version": "sparse-opd-exact-periodic-loop-v1",
                "detected": True,
                "detected_at_generated_token": detected_at,
                "repetition_onset": onset,
                "period_tokens": period,
                "repeated_tokens_at_detection": detected_at - onset,
                "completed_cycles_at_detection": (detected_at - onset) / period,
                "verification_tokens": verification_tokens,
                "minimum_generated_tokens": minimum_generated_tokens,
                "minimum_repeated_tokens": minimum_repeated_tokens,
                "minimum_cycles": minimum_cycles,
                "maximum_period": maximum_period,
            }
            if best is None or (detected_at, onset, period) < (
                int(best["detected_at_generated_token"]),
                int(best["repetition_onset"]),
                int(best["period_tokens"]),
            ):
                best = evidence
            break
    return best


def selected_positions(row, fraction=1.0, mask_repetition=True):
    """Return eligible response positions after optional repetition masking and LowP selection."""
    tokens = row["response_ids"]
    evidence = detect_exact_periodic_loop(tokens) if mask_repetition else None
    eligible = int(evidence["repetition_onset"]) if evidence else len(tokens)
    positions = list(range(eligible))
    if fraction < 1 and positions:
        logprobs = row["old_model_logprobs"]
        if len(logprobs) != len(tokens) or not all(math.isfinite(x) for x in logprobs):
            raise ValueError("LowP selection needs one finite unwarped log-probability per token")
        count = max(1, math.ceil(fraction * eligible))
        positions = sorted(sorted(positions, key=lambda i: (logprobs[i], i))[:count])
    return positions
