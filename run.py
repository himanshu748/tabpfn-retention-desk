"""Derive a prevalence-aware decisions table from Autofit Arena validations."""

from pathlib import Path
import json, argparse


def rates(r):
    n = 600
    # Identify every positive support consistent with both full-precision metrics.
    correct = round(n * r["accuracy"])
    for positives in range(1, n // 2):
        negatives = n - positives
        tp = round(
            (2 * r["balanced_accuracy"] - correct / negatives)
            / (1 / positives - 1 / negatives)
        )
        tn = correct - tp
        if (
            0 <= tp <= positives
            and 0 <= tn <= negatives
            and abs((tp / positives + tn / negatives) / 2 - r["balanced_accuracy"])
            < 1e-10
        ):
            yield positives, tp / positives, 1 - tn / negatives


def route(rows, rate, limit, spread=0):
    if not 0 <= spread <= min(rate, 1 - rate):
        raise ValueError("Invalid prevalence range")
    options = []
    for r in rows:
        if r["status"] != "ok":
            continue
        support = list(rates(r))
        if len(support) != 1:
            raise ValueError((r["name"], support))
        _, recall, fpr = support[0]
        calls = (rate * recall + (1 - rate) * fpr) * 1000
        peak = max(
            (q * recall + (1 - q) * fpr) * 1000 for q in (rate - spread, rate + spread)
        )
        if peak <= limit:
            options.append((recall, -peak, r["name"], calls))
    if not options:
        return {"action": "abstain"}
    recall, negative_peak, name, calls = max(options)
    return {
        "action": name,
        "expected_calls": round(calls, 1),
        "peak_expected_calls": round(-negative_peak, 1),
        "expected_reached_churners": round(1000 * rate * recall, 1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=0.26)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument(
        "--spread",
        type=float,
        default=0,
        help="Absolute uncertainty either side of the churn rate",
    )
    p.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("session.json")
    )
    a = p.parse_args()
    if not 0 <= a.rate <= 1 or not 0 <= a.limit <= 1000:
        p.error("invalid forecast or capacity")
    s = a.input.read_text()
    rows = (
        json.loads(s)
        if s.lstrip().startswith("[")
        else [json.loads(l) for l in s.splitlines() if l.strip()]
    )
    print(json.dumps(route(rows, a.rate, a.limit, a.spread)))
