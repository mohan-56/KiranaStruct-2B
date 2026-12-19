"""Generate leak-free KiranaStruct training seed and strictly held-out evaluation benchmark.

Disjoint pools of customers, products, prices, and sentence templates ensure zero
memorization leakage between data/seed_train.jsonl and data/eval_test.jsonl.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from schema import (
    check_internal_arithmetic,
    format_prompt,
    round2,
    validate_schema,
)

# Strictly disjoint customer pools
TRAIN_CUSTOMERS = [
    "Ramesh", "Suresh", "Lakshmi", "Venkat", "Priya", "Anil", "Sunita", "Kiran",
    "Mahesh", "Kavitha", "Deepak", "Padma", "Rajesh", "Swathi", "Manoj", "Rekha",
    "Srinivas", "Geeta", "Prakash", "Meena", "Nagaraju", "Pooja", "Harish", "Divya",
    "Shankar", "Anita", "Ravi", "Bhavani", "Naresh", "Jyothi",
]

TEST_CUSTOMERS = [
    "Arjun", "Savitha", "Babu", "Nirmala", "Gopal", "Radha", "Satish", "Vani",
    "Mohan", "Latha", "Dinesh", "Sarada", "Karthik", "Hema", "Prasad", "Uma",
]

# Strictly disjoint product pools: (canonical_name, allowed_units, price_choices)
TRAIN_PRODUCTS = [
    ("basmati rice", ["kg"], [120, 140, 145, 160]),
    ("sona masoori", ["kg"], [56, 60, 64, 68]),
    ("toor dal", ["kg"], [140, 155, 165, 180]),
    ("moong dal", ["kg"], [110, 125, 130]),
    ("chana dal", ["kg"], [85, 92, 100]),
    ("sugar", ["kg"], [44, 46, 48, 50]),
    ("jaggery", ["kg"], [70, 80, 90]),
    ("wheat flour", ["kg"], [42, 45, 48]),
    ("besan", ["kg"], [90, 100, 110]),
    ("sunflower oil", ["L"], [135, 145, 150, 160]),
    ("groundnut oil", ["L"], [180, 195, 210]),
    ("cow ghee", ["kg"], [580, 620, 660, 700]),
    ("milk", ["L"], [56, 60, 64, 68]),
    ("curd", ["packet"], [30, 35, 40]),
    ("tea powder", ["kg"], [320, 360, 400]),
    ("tamarind", ["kg"], [140, 160, 180]),
    ("red chilli powder", ["kg"], [280, 320, 360]),
    ("turmeric powder", ["kg"], [200, 240, 260]),
    ("onion", ["kg"], [32, 36, 40, 48]),
    ("potato", ["kg"], [28, 32, 36]),
    ("tomato", ["kg"], [30, 40, 50, 60]),
    ("eggs", ["dozen"], [72, 78, 84, 90]),
    ("soap bar", ["piece"], [28, 35, 42]),
    ("biscuit pack", ["packet"], [10, 20, 25, 30]),
    ("noodles pack", ["packet"], [14, 28, 56]),
    ("detergent", ["packet"], [65, 80, 95]),
    ("salt", ["packet"], [22, 25, 28]),
    ("paneer", ["kg"], [360, 400, 440]),
]

TEST_PRODUCTS = [
    ("ponni rice", ["kg"], [58, 62, 66]),
    ("urad dal", ["kg"], [136, 148, 164]),
    ("masoor dal", ["kg"], [104, 116, 128]),
    ("mustard oil", ["L"], [156, 168, 184]),
    ("sesame oil", ["L"], [240, 260, 280]),
    ("buffalo ghee", ["kg"], [640, 680, 720]),
    ("coffee powder", ["kg"], [440, 480, 520]),
    ("coriander powder", ["kg"], [220, 260, 300]),
    ("garlic", ["kg"], [160, 200, 240]),
    ("ginger", ["kg"], [120, 140, 160]),
    ("poha", ["kg"], [52, 60, 68]),
    ("rava", ["kg"], [48, 56, 64]),
    ("butter pack", ["packet"], [55, 58, 62]),
    ("shampoo bottle", ["bottle"], [115, 135, 165]),
    ("matchbox", ["box"], [12, 15, 20]),
    ("atta bag", ["bag"], [220, 245, 270]),
]

# Vernacular quantity expressions -> numeric value
FRACTIONS = {
    "hinglish": [
        (0.25, ["paav", "ek paav"]),
        (0.5, ["aadha", "half"]),
        (0.75, ["pauna", "teen paav"]),
        (1.25, ["sava", "sava ek"]),
        (1.5, ["dedh"]),
        (2.5, ["dhai"]),
    ],
    "tenglish": [
        (0.25, ["paavu", "oka paavu"]),
        (0.5, ["ara", "oka ara", "half"]),
        (0.75, ["muppavu"]),
        (1.25, ["okati paavu"]),
        (1.5, ["okati nara"]),
        (2.5, ["rendu nara"]),
    ],
    "indian_english": [
        (0.25, ["quarter"]),
        (0.5, ["half"]),
        (0.75, ["three-quarter"]),
        (1.25, ["one and a quarter"]),
        (1.5, ["one and a half"]),
        (2.5, ["two and a half"]),
    ],
}

WHOLE_QTYS = {
    "hinglish": [(1, ["1", "ek"]), (2, ["2", "do"]), (3, ["3", "teen"]), (4, ["4", "chaar"]), (5, ["5", "paanch"])],
    "tenglish": [(1, ["1", "oka"]), (2, ["2", "rendu"]), (3, ["3", "moodu"]), (4, ["4", "naalugu"]), (5, ["5", "aidu"])],
    "indian_english": [(1, ["1", "one"]), (2, ["2", "two"]), (3, ["3", "three"]), (4, ["4", "four"]), (5, ["5", "five"])],
}

UNIT_WORDS = {
    "kg": {"hinglish": ["kilo", "kg"], "tenglish": ["kilo", "kg"], "indian_english": ["kg", "kilo"]},
    "L": {"hinglish": ["liter", "litre"], "tenglish": ["liter", "litre"], "indian_english": ["L", "litre"]},
    "dozen": {"hinglish": ["dozen", "darjan"], "tenglish": ["dozen"], "indian_english": ["dozen"]},
    "piece": {"hinglish": ["piece", "nag"], "tenglish": ["piece", "pieces"], "indian_english": ["piece", "pieces"]},
    "packet": {"hinglish": ["packet", "pack"], "tenglish": ["packet", "packets"], "indian_english": ["packet", "pack"]},
    "bottle": {"hinglish": ["bottle", "botal"], "tenglish": ["bottle", "bottles"], "indian_english": ["bottle"]},
    "box": {"hinglish": ["box", "dabba"], "tenglish": ["box", "dabba"], "indian_english": ["box"]},
    "bag": {"hinglish": ["bag", "katta"], "tenglish": ["bag", "sanchi"], "indian_english": ["bag"]},
}


def pick_item(rng: random.Random, products: list[tuple[str, list[str], list[int]]], lang: str, use_fraction: bool) -> tuple[dict[str, Any], str]:
    if use_fraction:
        frac_candidates = [p for p in products if p[1][0] in ("kg", "L")]
        name, units, prices = rng.choice(frac_candidates)
        unit = units[0]
        qty, q_words = rng.choice(FRACTIONS[lang])
        q_str = rng.choice(q_words)
    else:
        name, units, prices = rng.choice(products)
        unit = units[0]
        qty, q_words = rng.choice(WHOLE_QTYS[lang])
        q_str = rng.choice(q_words)

    price = rng.choice(prices)
    u_word = rng.choice(UNIT_WORDS[unit][lang])
    line_total = round2(qty * price)

    if lang == "hinglish":
        phrase = rng.choice([
            f"{q_str} {u_word} {name} {price} rupaye {u_word}",
            f"{q_str} {u_word} {name} {price} ke bhav",
            f"{q_str} {u_word} {name} @{price}",
        ])
    elif lang == "tenglish":
        phrase = rng.choice([
            f"{q_str} {u_word} {name} {u_word} ki {price} rupayalu",
            f"{q_str} {u_word} {name} {price} rate lo",
            f"{q_str} {u_word} {name} @{price}",
        ])
    else:
        phrase = rng.choice([
            f"{q_str} {u_word} {name} at Rs {price} per {u_word}",
            f"{q_str} {u_word} {name} at {price}/{u_word}",
            f"{q_str} {u_word} {name} Rs {price} each",
        ])

    item = {
        "name": name,
        "qty": qty,
        "unit": unit,
        "unit_price": price,
        "line_total": line_total,
    }
    return item, phrase


def make_example(
    rng: random.Random,
    lang: str,
    bucket: str,
    customers: list[str],
    products: list[tuple[str, list[str], list[int]]],
    is_test: bool,
) -> tuple[str, dict[str, Any]]:
    cust = rng.choice(customers)

    if bucket == "simple_cash":
        n_items = rng.choice([1, 2])
        chosen_products = rng.sample(products, k=n_items)
        items, phrases = [], []
        for p in chosen_products:
            it, ph = pick_item(rng, [p], lang, use_fraction=False)
            items.append(it)
            phrases.append(ph)
        grand = round2(sum(i["line_total"] for i in items))
        pm = rng.choice(["cash", "UPI"])
        joined = (" aur " if lang == "hinglish" else " mariyu " if lang == "tenglish" else " and ").join(phrases)
        has_cust = rng.random() < 0.5
        c_val = cust if has_cust else None

        if lang == "hinglish":
            if pm == "UPI":
                t = f"{cust + ' ne ' if has_cust else ''}{joined} liya, pura paisa PhonePe UPI se de diya" if not is_test else f"{cust + ' ko ' if has_cust else ''}{joined} diya, full payment UPI se aaya"
            else:
                t = f"{cust + ' ko ' if has_cust else ''}{joined} becha, pura cash mil gaya" if not is_test else f"{cust + ' ne ' if has_cust else ''}{joined} kharida, full cash diya"
        elif lang == "tenglish":
            if pm == "UPI":
                t = f"{cust + ' ' if has_cust else ''}{joined} tisukunnaru, motham UPI lo pay chesaru" if not is_test else f"{cust + ' ki ' if has_cust else ''}{joined} ichamu, full amount GPay UPI vachindi"
            else:
                t = f"{cust + ' ' if has_cust else ''}{joined} konnaru, motham cash icharu" if not is_test else f"{cust + ' ki ' if has_cust else ''}{joined} amminamu, full cash pay chesaru"
        else:
            if pm == "UPI":
                t = f"Sold {joined}{' to ' + cust if has_cust else ''}, paid full amount via UPI" if not is_test else f"{cust + ' bought ' if has_cust else 'Walk-in sale: '}{joined}, settled completely on GPay UPI"
            else:
                t = f"Sold {joined}{' to ' + cust if has_cust else ''}, received full cash" if not is_test else f"{cust + ' purchased ' if has_cust else 'Cash bill: '}{joined}, paid in full by cash"

        gold = {
            "transaction_type": "sale_cash",
            "customer": c_val,
            "items": items,
            "grand_total": grand,
            "paid_amount": grand,
            "payment_mode": pm,
            "balance_due": 0,
            "needs_clarification": False,
            "clarification_reason": None,
        }
        return t, gold

    if bucket == "indian_fractions":
        n_items = rng.choice([1, 2])
        frac_pool = [p for p in products if p[1][0] in ("kg", "L")]
        chosen = rng.sample(frac_pool, k=n_items)
        items, phrases = [], []
        for idx, p in enumerate(chosen):
            it, ph = pick_item(rng, [p], lang, use_fraction=(idx == 0 or rng.random() < 0.7))
            items.append(it)
            phrases.append(ph)
        grand = round2(sum(i["line_total"] for i in items))
        is_credit = rng.random() < 0.45
        if is_credit:
            paid = 0
            pm = "credit"
            tx = "sale_credit"
        else:
            paid = grand
            pm = rng.choice(["cash", "UPI"])
            tx = "sale_cash"
        joined = (" aur " if lang == "hinglish" else " inka " if lang == "tenglish" else " and ").join(phrases)

        if lang == "hinglish":
            if is_credit:
                t = f"{cust} ke khate mein {joined} udhaar likh do" if not is_test else f"{cust} ji ka {joined} baki khate mein chadha do"
            else:
                pay_w = "UPI se" if pm == "UPI" else "cash mein"
                t = f"{cust} ne {joined} liya, pura hisaab {pay_w} chuka diya" if not is_test else f"{cust} ko {joined} diya, full bill {pay_w} mila"
        elif lang == "tenglish":
            if is_credit:
                t = f"{cust} khata lo {joined} appu rayandi" if not is_test else f"{cust} gariki {joined} credit lo veseyandi"
            else:
                pay_w = "UPI lo" if pm == "UPI" else "cash lo"
                t = f"{cust} {joined} tisukunnaru, motham {pay_w} kattaru" if not is_test else f"{cust} ki {joined} ichamu, full bill {pay_w} vachindi"
        else:
            if is_credit:
                t = f"Add {joined} to {cust}'s credit ledger, nothing paid today" if not is_test else f"{cust} took {joined} on full credit"
            else:
                t = f"{cust} bought {joined}, paid full bill by {pm}" if not is_test else f"Billed {cust} for {joined}, settled completely in {pm}"

        gold = {
            "transaction_type": tx,
            "customer": cust,
            "items": items,
            "grand_total": grand,
            "paid_amount": paid,
            "payment_mode": pm,
            "balance_due": round2(grand - paid),
            "needs_clarification": False,
            "clarification_reason": None,
        }
        return t, gold

    if bucket == "partial_credit_split":
        chosen = rng.sample(products, k=2)
        items, phrases = [], []
        for idx, p in enumerate(chosen):
            use_f = (idx == 0 and p[1][0] in ("kg", "L") and rng.random() < 0.65)
            it, ph = pick_item(rng, [p], lang, use_fraction=use_f)
            items.append(it)
            phrases.append(ph)
        grand = round2(sum(i["line_total"] for i in items))
        # Partial payment strictly less than grand total
        step_paid = max(20, int((grand * rng.choice([0.3, 0.4, 0.5, 0.6])) // 10) * 10)
        if step_paid >= grand:
            step_paid = max(10, int(grand // 2))
        bal = round2(grand - step_paid)
        pm_raw = rng.choice(["UPI", "cash"])
        joined = (" aur " if lang == "hinglish" else " mariyu " if lang == "tenglish" else " plus ").join(phrases)

        if lang == "hinglish":
            t = (
                f"{cust} bhai ke khate mein {joined} likho, {step_paid} rupaye {pm_raw} se diye baki udhaar"
                if not is_test
                else f"{cust} ne {joined} liya, abhi {step_paid} {pm_raw} diya aur baki pending rakha"
            )
        elif lang == "tenglish":
            t = (
                f"{cust} account lo {joined} rayandi, {step_paid} rupayalu {pm_raw} icharu migatha appu"
                if not is_test
                else f"{cust} garu {joined} tisukunnaru, {step_paid} {pm_raw} pay chesaru balance tarvata istaru"
            )
        else:
            t = (
                f"{cust} bought {joined}, paid Rs {step_paid} via {pm_raw} and kept the rest on credit"
                if not is_test
                else f"Order for {cust}: {joined}. Received {step_paid} in {pm_raw}, remaining balance pending"
            )

        gold = {
            "transaction_type": "sale_credit",
            "customer": cust,
            "items": items,
            "grand_total": grand,
            "paid_amount": step_paid,
            "payment_mode": pm_raw,
            "balance_due": bal,
            "needs_clarification": False,
            "clarification_reason": None,
        }
        return t, gold

    if bucket == "repayment_return_restock":
        sub = rng.choice(["credit_repayment", "return_refund", "supplier_purchase"])
        if sub == "credit_repayment":
            amt = rng.choice([150, 250, 350, 500, 750, 1000, 1250, 1500])
            pm = rng.choice(["UPI", "cash"])
            if lang == "hinglish":
                t = f"{cust} ne purana udhaar {amt} rupaye {pm} se chuka diya" if not is_test else f"{cust} ka pichla baki {amt} {pm} mein jama hua"
            elif lang == "tenglish":
                t = f"{cust} paatha appu {amt} rupayalu {pm} lo kattaru" if not is_test else f"{cust} garu old balance {amt} {pm} lo clear chesaru"
            else:
                t = f"{cust} cleared previous credit dues of Rs {amt} via {pm}" if not is_test else f"Received Rs {amt} by {pm} from {cust} towards old balance"

            gold = {
                "transaction_type": "credit_repayment",
                "customer": cust,
                "items": [],
                "grand_total": amt,
                "paid_amount": amt,
                "payment_mode": pm,
                "balance_due": 0,
                "needs_clarification": False,
                "clarification_reason": None,
            }
            return t, gold

        if sub == "return_refund":
            p = rng.choice(products)
            use_f = p[1][0] in ("kg", "L") and rng.random() < 0.4
            it, ph = pick_item(rng, [p], lang, use_fraction=use_f)
            grand = it["line_total"]
            refunded_now = rng.choice([True, False])
            paid = grand if refunded_now else 0
            pm = rng.choice(["cash", "UPI"]) if refunded_now else "credit"
            if lang == "hinglish":
                if refunded_now:
                    t = f"{cust} ne {ph} wapas kiya, {grand} rupaye {pm} se refund kar diya" if not is_test else f"{cust} ka {ph} return aaya, pura paisa {pm} mein wapas diya"
                else:
                    t = f"{cust} ne {ph} return kiya, paisa khate mein adjust karna hai" if not is_test else f"{cust} ne {ph} wapas de diya, refund abhi pending hai"
            elif lang == "tenglish":
                if refunded_now:
                    t = f"{cust} {ph} return chesaru, {grand} {pm} lo venakki ichamu" if not is_test else f"{cust} garu {ph} tirigi icharu, full refund {pm} lo pay chesamu"
                else:
                    t = f"{cust} {ph} return chesaru, amount khata lo adjust cheyali" if not is_test else f"{cust} {ph} venakki icharu, refund inka ivvaledu"
            else:
                if refunded_now:
                    t = f"{cust} returned {ph}, refunded full amount by {pm}" if not is_test else f"Return from {cust}: {ph}, paid back via {pm}"
                else:
                    t = f"{cust} returned {ph}, refund to be adjusted in credit ledger" if not is_test else f"Customer {cust} returned {ph}, refund not paid yet"

            gold = {
                "transaction_type": "return_refund",
                "customer": cust,
                "items": [it],
                "grand_total": grand,
                "paid_amount": paid,
                "payment_mode": pm,
                "balance_due": round2(grand - paid),
                "needs_clarification": False,
                "clarification_reason": None,
            }
            return t, gold

        # supplier_purchase
        p = rng.choice(products)
        name, units, prices = p
        unit = units[0]
        qty = rng.choice([5, 10, 15, 20])
        price = rng.choice(prices)
        u_word = rng.choice(UNIT_WORDS[unit][lang])
        grand = round2(qty * price)
        paid = rng.choice([0, grand, round2(grand / 2)])
        if paid == 0:
            pm = "credit"
        elif paid == grand:
            pm = rng.choice(["UPI", "cash"])
        else:
            pm = rng.choice(["UPI", "cash"])
        supplier = f"{cust} Traders"
        if lang == "hinglish":
            pay_txt = "pura udhaar par" if paid == 0 else (f"pura {pm} de diya" if paid == grand else f"{paid} {pm} diya baki pending")
            t = f"{supplier} se dukaan ka stock aaya: {qty} {u_word} {name} {price} ke rate par, {pay_txt}" if not is_test else f"Wholesale {supplier} se {qty} {u_word} {name} @{price} kharida, {pay_txt}"
        elif lang == "tenglish":
            pay_txt = "motham credit lo" if paid == 0 else (f"full {pm} lo kattamu" if paid == grand else f"{paid} {pm} ichamu balance pending")
            t = f"{supplier} nunchi shop stock vachindi: {qty} {u_word} {name} {price} rate, {pay_txt}" if not is_test else f"Supplier {supplier} daggara {qty} {u_word} {name} @{price} konnamu, {pay_txt}"
        else:
            pay_txt = "on full credit" if paid == 0 else (f"paid full via {pm}" if paid == grand else f"paid {paid} via {pm}, balance pending")
            t = f"Restocked from {supplier}: {qty} {u_word} {name} at Rs {price}/{u_word}, {pay_txt}" if not is_test else f"Wholesale purchase from {supplier} of {qty} {u_word} {name} at {price} each, {pay_txt}"

        gold = {
            "transaction_type": "supplier_purchase",
            "customer": supplier,
            "items": [{"name": name, "qty": qty, "unit": unit, "unit_price": price, "line_total": grand}],
            "grand_total": grand,
            "paid_amount": paid,
            "payment_mode": pm,
            "balance_due": round2(grand - paid),
            "needs_clarification": False,
            "clarification_reason": None,
        }
        return t, gold

    # bucket == "ambiguous_missing"
    p = rng.choice(products)
    name, units, _ = p
    unit = units[0]
    u_word = rng.choice(UNIT_WORDS[unit][lang])
    use_f = unit in ("kg", "L") and rng.random() < 0.5
    if use_f:
        qty, q_words = rng.choice(FRACTIONS[lang])
        q_str = rng.choice(q_words)
    else:
        qty, q_words = rng.choice(WHOLE_QTYS[lang])
        q_str = rng.choice(q_words)

    if lang == "hinglish":
        t = f"{cust} ko {q_str} {u_word} {name} udhaar diya, rate yaad nahi baad mein puchna" if not is_test else f"{cust} ke khate mein {q_str} {u_word} {name} likh do, bhav confirm nahi hai"
    elif lang == "tenglish":
        t = f"{cust} ki {q_str} {u_word} {name} appu ichamu, rate entha cheppaledu" if not is_test else f"{cust} khata lo {q_str} {u_word} {name} rayandi, price inka confirm kaaledu"
    else:
        t = f"Gave {q_str} {u_word} {name} to {cust} on credit, unit price not confirmed yet" if not is_test else f"Note {q_str} {u_word} {name} for {cust} on credit, rate missing"

    gold = {
        "transaction_type": "sale_credit",
        "customer": cust,
        "items": [{"name": name, "qty": qty, "unit": unit, "unit_price": None, "line_total": None}],
        "grand_total": None,
        "paid_amount": 0,
        "payment_mode": "credit",
        "balance_due": None,
        "needs_clarification": True,
        "clarification_reason": "missing_unit_price",
    }
    return t, gold


def build_split(n_total: int, seed: int, is_test: bool) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    langs = ["hinglish", "tenglish", "indian_english"]
    buckets = [
        "simple_cash",
        "indian_fractions",
        "partial_credit_split",
        "repayment_return_restock",
        "ambiguous_missing",
    ]
    customers = TEST_CUSTOMERS if is_test else TRAIN_CUSTOMERS
    products = TEST_PRODUCTS if is_test else TRAIN_PRODUCTS

    rows: list[dict[str, Any]] = []
    seen_transcripts: set[str] = set()
    idx = 0
    while len(rows) < n_total:
        lang = langs[idx % len(langs)]
        bucket = buckets[(idx // len(langs)) % len(buckets)]
        transcript, gold = make_example(rng, lang, bucket, customers, products, is_test=is_test)
        idx += 1

        if transcript in seen_transcripts:
            continue
        seen_transcripts.add(transcript)

        errs = validate_schema(gold)
        if errs or not check_internal_arithmetic(gold):
            raise RuntimeError(f"Generated invalid gold row: {errs} | {gold}")

        completion = json.dumps(gold, separators=(",", ":"), ensure_ascii=False)
        prompt = format_prompt(transcript)

        if is_test:
            rows.append({
                "id": f"eval_{len(rows)+1:03d}",
                "language": lang,
                "bucket": bucket,
                "transcript": transcript,
                "prompt": prompt,
                "gold": gold,
                "completion": completion,
            })
        else:
            rows.append({
                "prompt": prompt,
                "completion": completion,
            })
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = build_split(n_total=1500, seed=42, is_test=False)
    eval_rows = build_split(n_total=200, seed=2026, is_test=True)

    # Double-check zero transcript overlap
    train_prompts = {r["prompt"] for r in train_rows}
    eval_prompts = {r["prompt"] for r in eval_rows}
    assert len(train_prompts & eval_prompts) == 0, "Train/eval leakage detected!"

    train_path = out_dir / "seed_train.jsonl"
    eval_path = out_dir / "eval_test.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train_rows)} training rows -> {train_path}")
    print(f"Wrote {len(eval_rows)} held-out eval rows -> {eval_path}")


if __name__ == "__main__":
    main()
