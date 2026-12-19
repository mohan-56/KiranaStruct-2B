---
base_model: Qwen/Qwen3.5-2B
library_name: peft
license: apache-2.0
language:
  - en
  - hi
  - te
tags:
  - adaption
  - autoscientist
  - qwen3.5
  - lora
  - structured-output
  - json
  - indian-languages
  - hinglish
  - tenglish
  - retail
  - accounting
pipeline_tag: text-generation
---

# KiranaStruct-2B — Code-Mixed Indian Voice-to-Ledger Parser

**KiranaStruct-2B** is a compact, open-weight **2B LoRA fine-tune of `Qwen/Qwen3.5-2B`** trained with **Adaption Labs AutoScientist** for the **Adaptive Intelligence Challenge (Adaption × HackCulture)**.

It parses messy, real-world Indian merchant voice transcripts in **Hinglish, Tenglish (Telugu + English), and Indian English** into strict, mathematically verified accounting JSON—handling vernacular Indian fractions (`paav`, `aadha`/`ara`, `pauna`/`muppavu`, `sava`, `dedh`/`okati nara`, `dhai`/`rendu nara`), partial UPI + `udhaar`/`appu` credit splits, repayments, returns, wholesale restocks, and missing-price ambiguity detection without hallucinating numbers.

![KiranaStruct Benchmark Dispersion](benchmark_dispersion.png)

---

## Key Results (Strictly Held-Out OOD Benchmark, N = 200)

Evaluated on **200 strictly held-out, out-of-distribution (OOD)** merchant transcripts with **100% disjoint customer names, product catalogs, and sentence templates** (zero train/test overlap) using 5 deterministic Python metrics—plus **+87.4% gain** reported by Adaption AutoScientist's internal evaluation.

### Overall Metrics

| Model | Params | Strict JSON Schema | Tx Type Acc | Items & Fractions | Ledger Arithmetic | **End-to-End Exact Match** |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base, zero-shot) | 2B | 28.5% | 57.0% | 25.5% | 27.0% | **9.0%** |
| `Qwen/Qwen3.5-9B` (4.5× larger, 4-bit zero-shot) | 9B | 98.5% | 87.0% | 83.5% | 84.5% | **62.5%** |
| **`KiranaStruct-2B` (ours, LoRA)** | **2B** | **99.5%** | **79.5%** | **83.0%** | **83.0%** | **58.5%** |
| **Delta (`KiranaStruct-2B` vs `base_qwen35_2b`)** | — | **+71.0%** | **+22.5%** | **+57.5%** | **+56.0%** | **+49.5% (6.5×)** |

### Exact Match by Language

| Model | Hinglish | Indian English | Tenglish |
|---|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base) | 4.5% | 21.2% | 1.5% |
| `Qwen/Qwen3.5-9B` (4.5× larger) | 65.7% | 83.3% | 38.8% |
| **`KiranaStruct-2B` (ours)** | **65.7%** | **74.2%** | **35.8%** |

### Exact Match by Difficulty Bucket

| Model | Ambiguous / Missing | Indian Fractions | Partial Credit Split | Repayment / Return / Restock | Simple Cash |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base) | 0.0% | 0.0% | 7.7% | 15.4% | 21.4% |
| `Qwen/Qwen3.5-9B` (4.5× larger) | 84.6% | 65.9% | 51.3% | 48.7% | 61.9% |
| **`KiranaStruct-2B` (ours)** | **79.5%** | **68.3%** | **46.2%** | **38.5%** | **59.5%** |

### Highlights
* **6.5× End-to-End Exact Match jump** (`9.0% → 58.5%`, **+49.5 pts**) over base `Qwen/Qwen3.5-2B`.
* **Beats 4.5× larger `Qwen/Qwen3.5-9B`** on **Strict JSON Schema** (`99.5% vs 98.5%`) and **Indian Vernacular Fractions** (`68.3% vs 65.9%`), and **matches 9B on Hinglish** (`65.7% vs 65.7%`) at ~22% of the parameter count.
* **Zero-to-Hero on hard failure modes:** `0.0% → 68.3%` on Indian fractions, `0.0% → 79.5%` on ambiguous/missing-price refusal, and `1.5% → 35.8%` (**24×**) on Tenglish.

---

## Example Usage

> **Note:** `Qwen/Qwen3.5-2B` uses the `Qwen3_5ForConditionalGeneration` architecture (`AutoModelForImageTextToText`). Load the base model with `AutoModelForImageTextToText` so all 192 LoRA tensors under `model.language_model.layers.*` attach cleanly.

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.5-2B"
ADAPTER_REPO = "coding1701/KiranaStruct-2B"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO, trust_remote_code=True)
base = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base, ADAPTER_REPO).eval()

prompt = (
    'You are KiranaStruct, a strict accounting parser for Indian retail shop voice transcripts '
    'in Hinglish, Tenglish, and Indian English.\n'
    'Convert the input transcript into a single valid JSON object with EXACTLY these keys:\n'
    '{"transaction_type": one of ["sale_cash","sale_credit","credit_repayment","return_refund","supplier_purchase"], '
    '"customer": string or null, '
    '"items": [{"name": string, "qty": number, "unit": one of ["kg","g","L","ml","piece","dozen","packet","bag","bottle","box"], "unit_price": number or null, "line_total": number or null}], '
    '"grand_total": number or null, "paid_amount": number, '
    '"payment_mode": one of ["cash","UPI","credit","split","unknown"], '
    '"balance_due": number or null, "needs_clarification": boolean, "clarification_reason": string or null}\n\n'
    'Transcript: Hema ji ka sava ek kilo coffee powder @520 aur paav kg garlic 240 ke bhav baki khate mein chadha do\nJSON:'
)

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Training Summary
* **Hugging Face:** [coding1701/KiranaStruct-2B](https://huggingface.co/coding1701/KiranaStruct-2B)
* **Kaggle:** [coding17/kiranastruct-2b](https://www.kaggle.com/models/coding17/kiranastruct-2b)
* **Platform:** Adaption Labs (`AutoScientist`, `training_method="instruction"`)
* **Base Model:** `Qwen/Qwen3.5-2B` (LoRA `r=16`, `lora_alpha=32`, 192 language-model projection tensors, ~44 MB adapter)
* **Training Data:** 1,500 mathematically verified synthetic merchant ledger examples spanning Hinglish, Tenglish, and Indian English (disjoint from the 200-example OOD test set)
* **Final Eval Loss:** `0.0202` | **AutoScientist Internal Gain:** `+87.4%`

## Limitations
* Designed specifically for single-turn Indian retail/kirana voice transcripts in Hinglish, Tenglish, and Indian English.
* Complex multi-step repayments/returns and unseen regional slang can still require human confirmation (`needs_clarification` flag).
