# KiranaStruct-2B — Code-Mixed Indian Voice-to-Ledger AI Model

Built for the **[Adaptive Intelligence Challenge (Adaption Labs × HackCulture)](https://hackculture.io/hackathons/adaptive-intelligence-challenge)**.

**KiranaStruct-2B** is an open-weight **2B LoRA fine-tune (`44 MB`) of [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)** trained via **[Adaption Labs AutoScientist](https://docs.adaptionlabs.ai)**. It parses messy, real-world Indian retail shopkeeper voice transcripts in **Hinglish, Tenglish (Telugu + English), and Indian English** into strict, mathematically verified accounting JSON—handling vernacular Indian fractions (`paav`, `aadha`/`ara`, `pauna`/`muppavu`, `sava`, `dedh`/`okati nara`, `dhai`/`rendu nara`), partial UPI + `udhaar`/`appu` credit splits, repayments, returns, wholesale restocks, and missing-price ambiguity detection.

### Quick Links
* **Hugging Face Open Weights:** [coding1701/KiranaStruct-2B](https://huggingface.co/coding1701/KiranaStruct-2B)
* **Kaggle Open Weights & Eval Set:** [coding17/kiranastruct-2b](https://www.kaggle.com/models/coding17/kiranastruct-2b)
* **Concepts & Interview Study Guide:** [docs/CONCEPTS_LEARNED.md](docs/CONCEPTS_LEARNED.md)
* **Hugging Face Model Card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
* **Hackathon & Social Submission Copy:** [docs/SUBMISSION_COPY.md](docs/SUBMISSION_COPY.md)
* **Zero-Cost GPU Evaluation Notebook:** [notebooks/colab_eval_and_publish.ipynb](notebooks/colab_eval_and_publish.ipynb)

---

## Key Results

### 1. Independent Strictly Held-Out OOD Benchmark (`N = 200`)
To guarantee zero memorization, `data/eval_test.jsonl` uses **100% disjoint customer names, product catalogs, and sentence templates** from `data/seed_train.jsonl`, scored deterministically in pure Python (`src/evaluate.py`, zero LLM-as-a-judge):

| Model | Params | Strict JSON Schema | Tx Type Acc | Items & Fractions | Ledger Arithmetic | **End-to-End Exact Match** |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base, zero-shot) | 2B | 28.5% | 57.0% | 25.5% | 27.0% | **9.0%** |
| `Qwen/Qwen3.5-9B` (4.5× larger, 4-bit zero-shot) | 9B | 98.5% | 87.0% | 83.5% | 84.5% | **62.5%** |
| **`KiranaStruct-2B` (ours, LoRA)** | **2B** | **99.5%** | **79.5%** | **83.0%** | **83.0%** | **58.5%** |
| **Delta (`KiranaStruct-2B` vs `base_qwen35_2b`)** | — | **+71.0%** | **+22.5%** | **+57.5%** | **+56.0%** | **+49.5% (6.5×)** |

#### Exact Match by Language
| Model | Hinglish | Indian English | Tenglish |
|---|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base) | 4.5% | 21.2% | 1.5% |
| `Qwen/Qwen3.5-9B` (4.5× larger) | 65.7% | 83.3% | 38.8% |
| **`KiranaStruct-2B` (ours)** | **65.7%** | **74.2%** | **35.8%** |

#### Exact Match by Difficulty Bucket
| Model | Ambiguous / Missing | Indian Fractions | Partial Credit Split | Repayment / Return / Restock | Simple Cash |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` (base) | 0.0% | 0.0% | 7.7% | 15.4% | 21.4% |
| `Qwen/Qwen3.5-9B` (4.5× larger) | 84.6% | 65.9% | 51.3% | 48.7% | 61.9% |
| **`KiranaStruct-2B` (ours)** | **79.5%** | **68.3%** | **46.2%** | **38.5%** | **59.5%** |

![KiranaStruct Benchmark Dispersion](assets/benchmark_dispersion.png)

### 2. Adaption AutoScientist Internal Evaluation
AutoScientist achieved **`+87.4%` gain** over base `Qwen/Qwen3.5-2B` (final eval loss `0.0202`, LoRA `r=16`, `lora_alpha=32`, 192 language-model projection tensors):

![AutoScientist Win Rates](assets/autoscientist_win_rates.png)

---

## What We Built (End-to-End Pipeline)

1. **Task & Schema Design (`src/schema.py`):** Defined a strict 9-field retail ledger JSON schema covering 5 transaction types (`sale_cash`, `sale_credit`, `credit_repayment`, `return_refund`, `supplier_purchase`), Indian unit/fraction normalization, exact line/grand/balance arithmetic, and safe missing-price refusal (`needs_clarification=true` with `null` numeric fields).
2. **Leak-Free Dataset Construction (`src/build_datasets.py`):** Generated 1,500 verified training rows (`data/seed_train.jsonl`) and 200 strictly held-out OOD test rows (`data/eval_test.jsonl`) across Hinglish, Tenglish, and Indian English using disjoint customer, product, and template pools.
3. **Training via Adaption Labs (`src/adaption_pipeline.py`):** Uploaded `data/seed_train.jsonl` in direct `processing_mode="raw"` with `column_mapping={"prompt": "prompt", "completion": "completion"}` and trained `Qwen/Qwen3.5-2B` using `AutoScientist` (`training_method="instruction"`, `max_iterations=2`).
4. **Zero-Cost GPU Evaluation (`src/run_inference_hf.py`, `src/evaluate.py`, `notebooks/colab_eval_and_publish.ipynb`):** Benchmarked base `Qwen/Qwen3.5-2B`, 4.5× larger `Qwen/Qwen3.5-9B` (4-bit), and `KiranaStruct-2B` on Google Colab Free T4 GPU, then scored all 200 predictions deterministically and generated the dispersion chart (`src/plot_results.py`).
5. **Open-Weight Release (`docs/MODEL_CARD.md`, `docs/SUBMISSION_COPY.md`):** Published weights, evaluation scripts, benchmark charts, and reproducible predictions to Hugging Face and Kaggle.

---

## Repository Structure

```text
kiranastruct/
├── README.md                           # Project overview, verified results & reproduction guide
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes large checkpoints, archives, caches & .env
├── assets/
│   ├── benchmark_dispersion.png        # 2-panel OOD benchmark dispersion chart
│   └── autoscientist_win_rates.png     # Adaption AutoScientist +87.4% gain chart
├── data/
│   ├── seed_train.jsonl                # 1,500 verified training examples
│   └── eval_test.jsonl                 # 200 strictly held-out OOD test examples
├── docs/
│   ├── CONCEPTS_LEARNED.md             # Fine-tuning, LoRA, OOD eval & interview study guide
│   ├── MODEL_CARD.md                   # Hugging Face Model Card
│   └── SUBMISSION_COPY.md              # HackCulture, Kaggle & LinkedIn submission copy
├── notebooks/
│   └── colab_eval_and_publish.ipynb    # End-to-end Google Colab / Kaggle Free GPU notebook
├── results/
│   ├── base_qwen35_2b.jsonl            # Saved baseline predictions (Qwen3.5-2B)
│   ├── base_qwen35_9b.jsonl            # Saved 4.5x baseline predictions (Qwen3.5-9B)
│   ├── kiranastruct_2b.jsonl           # Saved fine-tuned predictions (KiranaStruct-2B)
│   └── report.json                     # Full deterministic benchmark JSON report
├── src/
│   ├── schema.py                       # Canonical JSON schema, prompt & validators
│   ├── build_datasets.py               # Leak-free train/test dataset generator
│   ├── adaption_pipeline.py            # Adaption SDK CLI (upload, invent, train, status, download)
│   ├── validate_invented.py            # Validator & arithmetic repair for synthetic data
│   ├── run_inference_hf.py             # Qwen3.5 VLM LoRA inference runner with non-zero weight check
│   ├── evaluate.py                     # Deterministic 5-metric benchmark evaluator
│   └── plot_results.py                 # Matplotlib chart generator
└── checkpoints/                        # Local-only binaries (gitignored; hosted on HF & Kaggle)
```

---

## Reproducing Everything Locally

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Re-score the Saved Predictions & Regenerate Charts (Instant, No GPU Needed)
```powershell
python src/evaluate.py --eval data/eval_test.jsonl --preds results/base_qwen35_2b.jsonl results/base_qwen35_9b.jsonl results/kiranastruct_2b.jsonl --save-json results/report.json
python src/plot_results.py --report results/report.json --out assets/benchmark_dispersion.png
```

### 3. Regenerate Datasets
```powershell
python src/build_datasets.py
```

### 4. Train on Adaption Labs (`AutoScientist`)
```powershell
$env:ADAPTION_API_KEY="pt_live_YOUR_KEY_HERE"
python src/adaption_pipeline.py upload --file data/seed_train.jsonl
python src/adaption_pipeline.py train --dataset-id <DATASET_ID> --model Qwen/Qwen3.5-2B --max-iterations 2
python src/adaption_pipeline.py status --run-id <RUN_ID>
python src/adaption_pipeline.py download --run-id <RUN_ID> --out checkpoints/best-checkpoint.tgz
```

---

## Important Engineering Notes (For Future Reference)
1. **Checkpoint Archive Format:** Adaption downloads `best-checkpoint.tgz` compressed with **Zstandard (`.tar.zst`)**. Extract with `tar --zstd -xf checkpoints/best-checkpoint.tgz -C checkpoints/extracted` (or Windows built-in `tar -xf`).
2. **Qwen3.5 LoRA Loader Gotcha:** `Qwen/Qwen3.5-2B` uses the multimodal `Qwen3_5ForConditionalGeneration` architecture (`AutoModelForImageTextToText`), where text LoRA weights live under `model.language_model.layers.*`. Loading via `AutoModelForCausalLM` silently skips all 192 LoRA tensors—`src/run_inference_hf.py` automatically detects this prefix, uses `AutoModelForImageTextToText`, and asserts that all `96/96` `lora_B` tensors are non-zero before running inference.
