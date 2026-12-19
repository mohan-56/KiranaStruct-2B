# Concepts Learned — KiranaStruct-2B Study & Interview Guide

A practical breakdown of every GenAI, fine-tuning, evaluation, and deployment concept used while building **KiranaStruct-2B** (code-mixed Indian voice-to-ledger AI model). Use this to review what you built or prepare for AI/ML engineering interviews.

---

## 1. Prompt Engineering vs. Fine-Tuning (When to Fine-Tune)

* **Prompt Engineering** gives instructions/examples inside the context window at inference time without changing model weights.
* **Fine-Tuning** updates model weights on domain-specific input/output pairs so the behavior is *baked into the model*.
* **Why we fine-tuned here:**
  * Base `Qwen/Qwen3.5-2B` with a detailed system prompt only achieved **28.5% Strict JSON Schema** and **9.0% End-to-End Exact Match** (**0.0%** on Indian vernacular fractions like `dedh`, `paav`, `sava`, `rendu nara`).
  * After fine-tuning on 1,500 verified examples, the **exact same 2B model** jumped to **99.5% Strict JSON Schema** and **58.5% End-to-End Exact Match** (**6.5×**), matching or beating **4.5× larger `Qwen/Qwen3.5-9B`** on schema compliance (`99.5% vs 98.5%`), Hinglish (`65.7% vs 65.7%`), and Indian fractions (`68.3% vs 65.9%`).
* **Rule of thumb:** Fine-tune when you need **strict output formats**, **domain/multilingual specialization**, **lower latency/cost via a smaller model (SLM)**, or **consistent refusal rules**.

---

## 2. Supervised Fine-Tuning (SFT) vs. Alignment (DPO / RLHF)

* **SFT (`training_method="instruction"`):** Teaches the model *what good outputs look like* using `(prompt, completion)` pairs via next-token cross-entropy loss (minimizing negative log-likelihood of the target JSON tokens).
  * In `KiranaStruct-2B`, SFT drove eval loss down to **`0.0202`** in 1 epoch (22 optimizer steps).
* **Alignment / DPO (`training_method="alignment"`):** Uses preference pairs `(prompt, chosen, rejected)` to push the model away from subtle failure modes (e.g., preferred strict JSON vs. rejected hallucinated prices). Useful as a second stage *after* SFT if stylistic or safety trade-offs remain.

---

## 3. LoRA (Low-Rank Adaptation) & PEFT

Full fine-tuning updates all ~2 billion parameters (requires huge GPU memory and produces a ~4 GB checkpoint per task). **LoRA** freezes the original base weights $W_0$ and injects two tiny trainable low-rank matrices $A$ and $B$ into attention & MLP linear layers:

$$W' = W_0 + \frac{\alpha}{r} B A$$

* **In `KiranaStruct-2B` (`adapter_config.json`):**
  * **Rank (`r = 16`):** Bottleneck dimension controlling adapter capacity.
  * **Scaling (`lora_alpha = 32`):** Effective scale factor $\alpha / r = 2.0$.
  * **Target modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention) + `gate_proj`, `up_proj`, `down_proj` (MLP) across the language model layers (**192 LoRA tensors** = 96 `lora_A` + 96 `lora_B`).
  * **Initialization trick:** `lora_A` is initialized randomly (Kaiming/Gaussian) while **`lora_B` is initialized to all zeros**, so at step 0 the adapter adds $B A = 0$ (starting smoothly from the exact base model).
  * **Why our checkpoint is only 44 MB:** Instead of storing 4 GB of base weights, we only store those 192 low-rank matrices in `adapter_model.safetensors`!

---

## 4. Automated ML Co-Optimization (Adaption AutoScientist)

Traditional fine-tuning requires manual sweeps over learning rate, batch size, LoRA rank, warmup schedules, and data mixtures. **Adaption AutoScientist** runs an automated closed-loop research cycle:
1. Splits off an internal validation slice from your dataset.
2. Trains candidate recipes (`max_iterations=2`).
3. Compares each trained checkpoint head-to-head against the base model using **win rate / relative gain** (our run achieved **`+87.4%` gain**).
4. Packages the best checkpoint for download (`best-checkpoint.tgz`).

---

## 5. Multimodal Architecture & Silent LoRA Key-Mismatch Debugging (Key Engineering Lesson!)

One of the most valuable real-world bugs we caught in this project:
* **Symptom:** On our first evaluation run, `kiranastruct_2b` produced the **exact same score to 0.1%** as `base_qwen35_2b` (`9.0%`) despite AutoScientist reporting `+87.4%` gain and eval loss `0.0202`.
* **Root Cause:** `Qwen/Qwen3.5-2B` is a multimodal **`Qwen3_5ForConditionalGeneration`** model whose text layers live under `model.language_model.layers.*`. When we loaded the base model via `AutoModelForCausalLM`, the layer path was `model.layers.*` (without `.language_model.`). PEFT matched **0 / 192** tensors silently and left all `lora_B` weights at **0**!
* **Fix (`src/run_inference_hf.py`):**
  1. Inspect `adapter_model.safetensors` header keys for `model.language_model.`.
  2. Load the base model with **`AutoModelForImageTextToText`** (`Qwen3_5ForConditionalGeneration`).
  3. Explicitly assert **`96/96 lora_B` tensors are non-zero** right after `PeftModel.from_pretrained(...)` so silent loading bugs are impossible!

---

## 6. Zero-Leakage Out-of-Distribution (OOD) Evaluation

A common mistake in ML benchmarks is evaluating on sentences that share customers, items, or templates with training data—inflating scores via memorization.
* **How we prevented data leakage (`src/build_datasets.py`):**
  * **Disjoint customers:** 30 train names (`Ramesh`, `Lakshmi`, …) vs. 16 completely unseen test names (`Arjun`, `Hema`, `Vani`, …).
  * **Disjoint products:** 28 train items (`basmati rice`, `toor dal`, …) vs. 16 unseen test items (`ponni rice`, `coffee powder`, `poha`, …).
  * **Disjoint sentence templates:** Separate phrasing styles for train vs. test across **Hinglish, Tenglish, and Indian English**.
  * **Zero overlap assertion:** Verified `len(train_prompts & eval_prompts) == 0`.
* **Result:** Our **+49.5% End-to-End Exact Match jump** proves true generalization to unseen merchants, products, and phrasings.

---

## 7. Deterministic Evaluation vs. LLM-as-a-Judge

* **LLM-as-a-Judge** asks a frontier model (e.g., GPT-4/Gemini) to grade responses on a 1–5 scale. It is useful for open-ended prose, but it costs money, is non-deterministic, and can suffer judge bias.
* **Deterministic Evaluation (`src/evaluate.py`)** uses pure code to check exact ground-truth properties:
  1. `Strict JSON Schema %` — raw JSON with zero markdown fences, exact 9 keys, valid types/enums.
  2. `Tx Type Acc %` — exact 5-class classification.
  3. `Items & Fractions %` — exact item names, normalized SI units, and Indian fractional quantities (`paav=0.25`, `sava=1.25`, `dedh=1.5`, `rendu nara=2.5`).
  4. `Ledger Arithmetic %` — exact `line_total = qty × unit_price`, `grand_total`, `paid_amount`, and `balance_due = grand_total - paid_amount` (plus strict `null` handling when ambiguous).
  5. `End-to-End Exact Match %` — all fields + strict JSON simultaneously exact.
* **Benefit:** 100% reproducible, ₹0 evaluation cost, and instant error diagnosis by language and difficulty bucket.

---

## 8. Quantization (`bfloat16` vs. 4-bit NF4 `bitsandbytes`)

* **FP32** uses 4 bytes/param (`9B` model ≈ 36 GB VRAM — won't fit on a 16 GB Colab T4 GPU).
* **`bfloat16` / `float16`** uses 2 bytes/param (`2B` model ≈ 4 GB VRAM — runs easily on a T4 GPU).
* **4-bit NF4 (`BitsAndBytesConfig(load_in_4bit=True)`)** compresses weights to ~0.5 bytes/param (`9B` model ≈ 5.5 GB VRAM), letting us benchmark 4.5× larger **`Qwen/Qwen3.5-9B`** on the exact same free 16 GB T4 GPU!

---

## 9. Small Language Models (SLMs) & Edge Deployment

* Why build a **2B model** instead of calling a 70B+ API?
  * **Cost & Latency:** A 2B model costs pennies to serve (or runs offline on a smartphone/laptop in 4-bit GGUF) with sub-second response times.
  * **Specialization wins:** Narrow, domain-tuned SLMs routinely match or beat much larger general models on structured enterprise tasks (here `KiranaStruct-2B` beat 4.5× larger `Qwen/Qwen3.5-9B` on Strict JSON Schema `99.5% vs 98.5%` and Indian Fractions `68.3% vs 65.9%`).

---

## 10. Open-Weight Publishing & File Formats

* **`.safetensors`:** Safe, fast, zero-code-execution tensor storage format (replaces insecure Python pickle `.bin` files).
* **`.tar.zst` (Zstandard):** High-ratio, fast compression used by Adaption for checkpoint downloads (magic bytes `28 B5 2F FD`).
* **Model Card (`docs/MODEL_CARD.md`):** Standard documentation on Hugging Face & Kaggle describing base model, license, training data, reproducible benchmarks, code usage, and limitations.

---

## 11. Quick Interview Q&A Cheat Sheet

1. **"Why did you fine-tune a 2B model instead of prompting GPT-4 or Qwen-9B?"**  
   *For Indian retail/kirana voice billing, inference must be ultra-cheap and fast (eventually edge/offline). Base 2B got only 9% exact match, but fine-tuning with a 44 MB LoRA adapter pushed it to 58.5% (6.5×)—beating 4.5× larger Qwen3.5-9B on JSON schema validity (99.5%) and Indian vernacular fractions (68.3%).*
2. **"How did you prove the model didn't just memorize training examples?"**  
   *I constructed a strictly held-out 200-row OOD benchmark with 100% disjoint customer names, product catalogs, and phrasing templates across Hinglish, Tenglish, and Indian English, scored with deterministic Python schema and arithmetic checks.*
3. **"What was the hardest bug you hit and how did you debug it?"**  
   *My first eval showed +0.0% delta despite 0.0202 eval loss. I inspected the safetensors header bytes, discovered the LoRA weights targeted `model.language_model.layers.*` under `Qwen3_5ForConditionalGeneration`, switched the loader from `AutoModelForCausalLM` to `AutoModelForImageTextToText`, and added an explicit runtime assertion verifying all 96/96 `lora_B` tensors are non-zero.*
4. **"How would you improve accuracy from 58.5% to 85%+ in v2?"**  
   *Looking at the bucket breakdown, Tenglish (35.8%) and `repayment_return_restock` (38.5%) are the main gaps—and the model only trained for 1 epoch (22 steps). In v2, I would inspect the failure JSONs, add ~500 targeted Tenglish + return/restock examples, train for 2–3 epochs (or run a DPO alignment pass on hard failure pairs).*
