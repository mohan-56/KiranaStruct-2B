"""Validate, mathematically repair, and merge datasets downloaded from Adaption Invent/Adaptive Data.

Ensures zero math bugs or schema violations enter AutoScientist training, and strips any
accidental overlap with data/eval_test.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from schema import (
    check_internal_arithmetic,
    extract_json_strict,
    format_prompt,
    round2,
    validate_schema,
)


def repair_arithmetic(obj: dict[str, Any]) -> dict[str, Any]:
    """Deterministically recompute line_totals, grand_total, and balance_due when not ambiguous."""
    if obj.get("needs_clarification"):
        return obj
    tx = obj.get("transaction_type")
    if tx == "credit_repayment":
        paid = round2(float(obj.get("paid_amount", 0)))
        obj["items"] = []
        obj["grand_total"] = paid
        obj["paid_amount"] = paid
        obj["balance_due"] = 0
        return obj

    running = 0.0
    for it in obj.get("items", []):
        if it.get("qty") is None or it.get("unit_price") is None:
            return obj
        lt = round2(float(it["qty"]) * float(it["unit_price"]))
        it["line_total"] = lt
        running += lt
    obj["grand_total"] = round2(running)
    paid = round2(float(obj.get("paid_amount", 0)))
    obj["paid_amount"] = paid
    obj["balance_due"] = round2(obj["grand_total"] - paid)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", type=Path, required=True)
    parser.add_argument("--eval", type=Path, default=Path("data/eval_test.jsonl"))
    parser.add_argument("--merge-seed", type=Path, default=Path("data/seed_train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/final_train.jsonl"))
    args = parser.parse_args()

    eval_transcripts = set()
    if args.eval.exists():
        for line in args.eval.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_transcripts.add(json.loads(line)["transcript"].strip().lower())

    kept: list[dict[str, str]] = []
    dropped = 0
    for line in args.in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt") or row.get("instruction") or ""
        completion = row.get("completion") or row.get("response") or row.get("output") or ""
        if not prompt or not completion:
            dropped += 1
            continue

        # Normalize prompt format if Invent only produced the raw transcript
        if "Transcript:" not in prompt:
            raw_t = prompt.strip()
            if raw_t.lower() in eval_transcripts:
                dropped += 1
                continue
            prompt = format_prompt(raw_t)
        else:
            for et in eval_transcripts:
                if et and et in prompt.lower():
                    dropped += 1
                    prompt = ""
                    break
            if not prompt:
                continue

        obj, _ = extract_json_strict(completion)
        if obj is None:
            dropped += 1
            continue

        errs = validate_schema(obj)
        if errs:
            dropped += 1
            continue

        obj = repair_arithmetic(obj)
        if not check_internal_arithmetic(obj):
            dropped += 1
            continue

        kept.append({
            "prompt": prompt,
            "completion": json.dumps(obj, separators=(",", ":"), ensure_ascii=False),
        })

    print(f"Invented file: kept {len(kept)} verified rows, dropped {dropped} noisy rows.")

    merged: list[dict[str, str]] = []
    seen = set()
    if args.merge_seed and args.merge_seed.exists():
        for line in args.merge_seed.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["prompt"] not in seen:
                    seen.add(r["prompt"])
                    merged.append({"prompt": r["prompt"], "completion": r["completion"]})

    for r in kept:
        if r["prompt"] not in seen:
            seen.add(r["prompt"])
            merged.append(r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(merged)} total verified training rows -> {args.out}")


if __name__ == "__main__":
    main()
