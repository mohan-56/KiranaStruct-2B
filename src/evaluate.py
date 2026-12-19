"""Deterministic 5-metric evaluation harness for KiranaStruct.

Usage:
  python evaluate.py --eval data/eval_test.jsonl --preds results/base_2b.jsonl results/kiranastruct_2b.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from schema import (
    close_num,
    extract_json_strict,
    norm_str,
    validate_schema,
)


def items_match(pred_items: Any, gold_items: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return (items_qty_unit_match, line_totals_match) independent of item order."""
    if not isinstance(pred_items, list) or len(pred_items) != len(gold_items):
        return False, False
    if len(gold_items) == 0:
        return True, True

    def sort_key(it: dict[str, Any]) -> tuple[str, str]:
        return (norm_str(it.get("name")), norm_str(it.get("unit")))

    p_sorted = sorted([i for i in pred_items if isinstance(i, dict)], key=sort_key)
    g_sorted = sorted(gold_items, key=sort_key)
    if len(p_sorted) != len(g_sorted):
        return False, False

    qty_unit_ok = True
    line_tot_ok = True
    for p, g in zip(p_sorted, g_sorted):
        # Allow minor substring equivalence on product name (e.g. "ponni rice" == "ponni rice")
        p_name, g_name = norm_str(p.get("name")), norm_str(g.get("name"))
        name_ok = (p_name == g_name) or (g_name in p_name) or (p_name in g_name and len(p_name) >= 3)
        unit_ok = norm_str(p.get("unit")) == norm_str(g.get("unit"))
        qty_ok = close_num(p.get("qty"), g.get("qty"))
        up_ok = close_num(p.get("unit_price"), g.get("unit_price"))
        lt_ok = close_num(p.get("line_total"), g.get("line_total"))

        if not (name_ok and unit_ok and qty_ok and up_ok):
            qty_unit_ok = False
        if not lt_ok:
            line_tot_ok = False

    return qty_unit_ok, line_tot_ok


def score_one(pred_text: str, gold: dict[str, Any]) -> dict[str, bool]:
    obj, is_strict_raw = extract_json_strict(pred_text)
    if obj is None:
        return {
            "strict_schema": False,
            "tx_type": False,
            "items_norm": False,
            "arithmetic": False,
            "exact_match": False,
        }

    schema_errs = validate_schema(obj)
    strict_schema = is_strict_raw and (len(schema_errs) == 0)

    tx_ok = obj.get("transaction_type") == gold["transaction_type"]
    items_ok, line_tot_ok = items_match(obj.get("items"), gold["items"])

    arith_ok = (
        line_tot_ok
        and close_num(obj.get("grand_total"), gold["grand_total"])
        and close_num(obj.get("paid_amount"), gold["paid_amount"])
        and close_num(obj.get("balance_due"), gold["balance_due"])
    )

    cust_ok = norm_str(obj.get("customer")) == norm_str(gold["customer"])
    pm_ok = norm_str(obj.get("payment_mode")) == norm_str(gold["payment_mode"])
    clar_ok = obj.get("needs_clarification") is gold["needs_clarification"]

    exact = strict_schema and tx_ok and items_ok and arith_ok and cust_ok and pm_ok and clar_ok

    return {
        "strict_schema": strict_schema,
        "tx_type": tx_ok,
        "items_norm": items_ok,
        "arithmetic": arith_ok,
        "exact_match": exact,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_predictions(eval_rows: list[dict[str, Any]], pred_path: Path) -> dict[str, Any]:
    pred_rows = load_jsonl(pred_path)
    pred_map = {r["id"]: r["prediction"] for r in pred_rows}

    totals = defaultdict(int)
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_lang = defaultdict(int)
    n_bucket = defaultdict(int)
    failures: list[dict[str, Any]] = []

    for row in eval_rows:
        rid = row["id"]
        pred_text = pred_map.get(rid, "")
        res = score_one(pred_text, row["gold"])
        lang = row["language"]
        bucket = row["bucket"]
        n_lang[lang] += 1
        n_bucket[bucket] += 1
        for k, v in res.items():
            if v:
                totals[k] += 1
                by_lang[lang][k] += 1
                by_bucket[bucket][k] += 1
        if not res["exact_match"] and len(failures) < 10:
            failures.append({
                "id": rid,
                "language": lang,
                "bucket": bucket,
                "transcript": row["transcript"],
                "gold": row["gold"],
                "prediction": pred_text,
                "scores": res,
            })

    n = len(eval_rows)
    pct = lambda c, d: round(100.0 * c / d, 1) if d else 0.0

    summary = {
        "model": pred_path.stem,
        "n": n,
        "overall": {k: pct(totals[k], n) for k in ("strict_schema", "tx_type", "items_norm", "arithmetic", "exact_match")},
        "by_language": {
            lang: pct(by_lang[lang]["exact_match"], n_lang[lang]) for lang in sorted(n_lang)
        },
        "by_bucket": {
            b: pct(by_bucket[b]["exact_match"], n_bucket[b]) for b in sorted(n_bucket)
        },
        "sample_failures": failures,
    }
    return summary


def print_markdown_report(summaries: list[dict[str, Any]]) -> None:
    print("\n## Overall Benchmark Results (N = {})\n".format(summaries[0]["n"]))
    print("| Model | Strict JSON Schema | Tx Type Acc | Items & Fractions | Ledger Arithmetic | **End-to-End Exact Match** |")
    print("|---|---:|---:|---:|---:|---:|")
    for s in summaries:
        o = s["overall"]
        print(
            f"| `{s['model']}` | {o['strict_schema']:.1f}% | {o['tx_type']:.1f}% | "
            f"{o['items_norm']:.1f}% | {o['arithmetic']:.1f}% | **{o['exact_match']:.1f}%** |"
        )

    if len(summaries) >= 2:
        base = summaries[0]["overall"]
        best = summaries[-1]["overall"]
        print(
            f"| **Delta (`{summaries[-1]['model']}` vs `{summaries[0]['model']}`)** | "
            f"**{best['strict_schema']-base['strict_schema']:+.1f}%** | "
            f"**{best['tx_type']-base['tx_type']:+.1f}%** | "
            f"**{best['items_norm']-base['items_norm']:+.1f}%** | "
            f"**{best['arithmetic']-base['arithmetic']:+.1f}%** | "
            f"**{best['exact_match']-base['exact_match']:+.1f}%** |"
        )

    langs = list(summaries[0]["by_language"].keys())
    print("\n## Exact Match by Language\n")
    print("| Model | " + " | ".join(langs) + " |")
    print("|---|" + "|".join(["---:"] * len(langs)) + "|")
    for s in summaries:
        vals = " | ".join(f"{s['by_language'][l]:.1f}%" for l in langs)
        print(f"| `{s['model']}` | {vals} |")

    buckets = list(summaries[0]["by_bucket"].keys())
    print("\n## Exact Match by Difficulty Bucket\n")
    print("| Model | " + " | ".join(buckets) + " |")
    print("|---|" + "|".join(["---:"] * len(buckets)) + "|")
    for s in summaries:
        vals = " | ".join(f"{s['by_bucket'][b]:.1f}%" for b in buckets)
        print(f"| `{s['model']}` | {vals} |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, default=Path("data/eval_test.jsonl"))
    parser.add_argument("--preds", type=Path, nargs="+", required=True)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    eval_rows = load_jsonl(args.eval)
    summaries = [evaluate_predictions(eval_rows, p) for p in args.preds]
    print_markdown_report(summaries)

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full evaluation report to {args.save_json}")


if __name__ == "__main__":
    main()
