# KiranaStruct-2B — Submission Copy (HackCulture, Kaggle & LinkedIn)

---

## 1. HackCulture Submission Write-Up

### Project Title
**KiranaStruct-2B: Edge-Ready Code-Mixed Indian Voice-to-Ledger AI Model**

### Problem Statement
Millions of Indian kirana stores, wholesalers, and WhatsApp merchants track daily sales, `udhaar` (credit), and UPI payments via messy voice notes in code-mixed regional languages (**Hinglish, Tenglish, Indian English**). Calling frontier cloud LLMs for every transaction is costly and slow, while small open-weight models fail badly on Indian vernacular fractions (`paav`, `aadha`/`ara`, `pauna`/`muppavu`, `sava`, `dedh`/`okati nara`, `dhai`/`rendu nara`), strict accounting JSON, credit balance arithmetic, and missing-price refusal.

### Solution & Adaption Workflow
Using **Adaption Labs (`AutoScientist`)**, I fine-tuned a compact **2B LoRA adapter (`44 MB`)** on **`Qwen/Qwen3.5-2B`** trained on 1,500 mathematically verified, schema-validated code-mixed merchant ledger examples.

### Quantitative Benchmark Proof (Strictly Held-Out OOD Test Set, N = 200)
To eliminate memorization, the 200-example test set uses **100% disjoint customers, product catalogs, and phrasing templates** across 3 languages and 5 difficulty buckets, evaluated with 5 deterministic Python metrics (no subjective LLM-as-a-judge):

| Model | Strict JSON Schema | Tx Type Acc | Items & Fractions | Ledger Arithmetic | **End-to-End Exact Match** |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base) | 28.5% | 57.0% | 25.5% | 27.0% | **9.0%** |
| `Qwen/Qwen3.5-9B` (4.5× larger baseline) | 98.5% | 87.0% | 83.5% | 84.5% | **62.5%** |
| **`KiranaStruct-2B` (ours)** | **99.5%** | **79.5%** | **83.0%** | **83.0%** | **58.5%** |
| **Delta vs Base 2B** | **+71.0%** | **+22.5%** | **+57.5%** | **+56.0%** | **+49.5% (6.5×)** |

* **AutoScientist Internal Evaluation:** `+87.4% gain` over base `Qwen/Qwen3.5-2B` (final eval loss `0.0202`).
* **Outperforms 4.5× larger `Qwen/Qwen3.5-9B`** on **Strict JSON Schema (`99.5% vs 98.5%`)** and **Indian Fractions (`68.3% vs 65.9%`)**, and **ties 9B on Hinglish (`65.7% vs 65.7%`)**.
* **Massive dispersion on hard edge cases:** `0.0% → 68.3%` on Indian fractions, `0.0% → 79.5%` on ambiguous/missing-price detection, and `1.5% → 35.8%` (**24×**) on Tenglish.

### Links
* **Hugging Face Open Weights:** https://huggingface.co/coding1701/KiranaStruct-2B
* **Kaggle Open Weights & Eval Set:** https://www.kaggle.com/models/coding17/kiranastruct-2b

---

## 2. Kaggle Model Summary (Short Description)
**KiranaStruct-2B** is a compact 44 MB LoRA adapter for `Qwen/Qwen3.5-2B` trained via Adaption Labs AutoScientist to convert code-mixed Indian merchant voice transcripts (Hinglish, Tenglish, Indian English) into strict, mathematically verified accounting JSON. On a strictly held-out 200-example OOD benchmark, it boosts End-to-End Exact Match from **9.0% → 58.5% (+49.5 pts, 6.5×)**, Strict JSON Schema from **28.5% → 99.5% (+71.0 pts)**, and beats 4.5× larger `Qwen/Qwen3.5-9B` on Indian vernacular fractions (`68.3% vs 65.9%`).

---

## 3. LinkedIn Post (Tagging Adaption & HackCulture)

Built and released **KiranaStruct-2B** — a tiny **2B open-weight model (44 MB LoRA)** that parses messy Indian shopkeeper voice notes in **Hinglish, Tenglish, and Indian English** into strict, verified accounting JSON!

Why? Millions of small Indian retailers record daily sales, `udhaar` (credit), and UPI splits in code-mixed speech like *"Hema ji ka sava ek kilo coffee powder @520 aur paav kg garlic 240 ke bhav baki khate mein chadha do"*. Base small models fail hard on Indian fractions (`dedh`, `paav`, `sava`, `ara`, `rendu nara`), strict JSON schemas, and credit balance math.

Using **@Adaption** (`AutoScientist`) for the **Adaptive Intelligence Challenge** on **@HackCulture**, I trained `KiranaStruct-2B` on `Qwen/Qwen3.5-2B` and benchmarked it on a strictly held-out 200-example OOD test set (100% unseen customers, items, and phrasings):

📊 **Base `Qwen3.5-2B` → `KiranaStruct-2B`:**
- Strict JSON Schema: `28.5%` → **`99.5%`** (**+71.0%**, beats 4.5× larger `Qwen3.5-9B`!)
- Items & Indian Fractions: `25.5%` → **`83.0%`** (**+57.5%**)
- Ledger Arithmetic: `27.0%` → **`83.0%`** (**+56.0%**)
- End-to-End Exact Match: `9.0%` → **`58.5%`** (**+49.5% — 6.5× jump!**)
- Indian Fractions Bucket: `0.0%` → **`68.3%`** (beats `Qwen3.5-9B` at `65.9%`!)
- Hinglish Exact Match: `4.5%` → **`65.7%`** (matches 4.5× larger `Qwen3.5-9B`!)
- AutoScientist Internal Gain: **`+87.4%`**

Open weights, eval benchmark, and reproducible code are live:
🤗 Hugging Face: https://huggingface.co/coding1701/KiranaStruct-2B
📊 Kaggle: https://www.kaggle.com/models/coding17/kiranastruct-2b

*(Attach `results/benchmark_dispersion.png` + your AutoScientist 87.4% screenshot!)*

#AdaptiveIntelligenceChallenge #AdaptionLabs #HackCulture #OpenWeights #SmallLanguageModels #AI #IndiaAI #FineTuning
