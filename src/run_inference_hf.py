"""Free zero-cost inference runner for Google Colab, Kaggle Free GPU, or local GPU/CPU.

Supports:
  1) Base Hugging Face model (e.g. Qwen/Qwen3.5-2B or Qwen/Qwen3.5-9B)
  2) Downloaded Adaption checkpoint (merged weights dir or LoRA adapter dir via --adapter)
     Automatically detects multimodal Qwen3_5ForConditionalGeneration adapters whose LoRA
     keys live under `model.language_model.layers...` and verifies non-zero LoRA weights loaded.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def adapter_uses_language_model_prefix(adapter_dir: str) -> bool:
    st_path = Path(adapter_dir) / "adapter_model.safetensors"
    if not st_path.exists():
        return False
    raw = st_path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len])
    return any("model.language_model." in k for k in hdr.keys())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local merged checkpoint path")
    parser.add_argument("--adapter", type=str, default=None, help="Optional local LoRA adapter directory")
    parser.add_argument("--eval", type=Path, default=Path("data/eval_test.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for quick dry runs (0=all)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit quantization (useful for 9B on T4)")
    args = parser.parse_args()

    tok_src = args.adapter if (args.adapter and (Path(args.adapter) / "tokenizer_config.json").exists()) else args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        model_kwargs["torch_dtype"] = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else torch.float32
        )

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    use_vlm_loader = (
        AutoModelForImageTextToText is not None
        and (
            (args.adapter and adapter_uses_language_model_prefix(args.adapter))
            or any("ForConditionalGeneration" in a for a in archs)
        )
    )

    loader_cls = AutoModelForImageTextToText if use_vlm_loader else AutoModelForCausalLM
    print(f"Loading model: {args.model} via {loader_cls.__name__} ...")
    model = loader_cls.from_pretrained(args.model, **model_kwargs)

    if args.adapter:
        from peft import PeftModel
        print(f"Loading LoRA adapter: {args.adapter} ...")
        model = PeftModel.from_pretrained(model, args.adapter)
        lora_b_params = [p for n, p in model.named_parameters() if "lora_B" in n]
        nonzero_b = sum(1 for p in lora_b_params if p.detach().abs().sum().item() > 0)
        print(f"Verified LoRA adapter: {nonzero_b}/{len(lora_b_params)} lora_B tensors are non-zero.")
        if nonzero_b == 0:
            raise RuntimeError(
                "0 LoRA tensors matched the base model! Check model class (AutoModelForImageTextToText vs AutoModelForCausalLM)."
            )

    model.eval()

    rows = [json.loads(l) for l in args.eval.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        for i, row in enumerate(rows, 1):
            messages = [{"role": "user", "content": row["prompt"]}]
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            fout.write(json.dumps({"id": row["id"], "prediction": pred}, ensure_ascii=False) + "\n")
            if i % 20 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] completed", flush=True)

    print(f"Saved predictions -> {args.out}")


if __name__ == "__main__":
    main()
