"""End-to-end Adaption Labs CLI for KiranaStruct.

Subcommands:
  python src/adaption_pipeline.py list-models
  python src/adaption_pipeline.py list-datasets
  python src/adaption_pipeline.py download-dataset --dataset-id <ID> --out data/invented_raw.jsonl
  python src/adaption_pipeline.py upload --file data/seed_train.jsonl
  python src/adaption_pipeline.py invent --rows 400 --name kiranastruct-invented --out data/invented_raw.jsonl
  python src/adaption_pipeline.py train --dataset-id <ID> --model Qwen/Qwen3.5-2B --max-iterations 2
  python src/adaption_pipeline.py status --run-id <RUN_ID>
  python src/adaption_pipeline.py download --run-id <RUN_ID> --out checkpoints/best-checkpoint.tgz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from adaption import Adaption

from schema import SYSTEM_PROMPT


INVENT_PROMPT = (
    "Create an instruction-tuning dataset for KiranaStruct, an Indian retail shop voice-to-ledger JSON parser. "
    "Each prompt starts with the exact KiranaStruct system instructions followed by a realistic, natural Indian merchant "
    "voice transcript in Hinglish, Tenglish (Telugu+English), or Indian English covering cash/UPI sales, Indian fractional "
    "quantities (paav=0.25, aadha/ara=0.5, pauna/muppavu=0.75, sava=1.25, dedh/okati nara=1.5, dhai/rendu nara=2.5), "
    "partial UPI+udhaar credit splits, credit repayments, customer returns/refunds, wholesale restocks, and ambiguous "
    "transcripts with missing prices where needs_clarification=true. "
    "Each completion MUST be strictly raw minified JSON with exact arithmetic and zero extra prose, matching:\n"
    f"{SYSTEM_PROMPT}"
)


def cmd_list_models(client: Adaption) -> None:
    resp = client.autoscientist.list_models()
    for m in resp.models:
        print(f"{m.id} | {m.api_model_size} | {m.methods}")


def _ds_id(obj: object) -> str:
    return str(getattr(obj, "dataset_id", None) or getattr(obj, "id", None))


def _save_dataset(client: Adaption, dataset_id: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = client.datasets.download(dataset_id, file_format="jsonl")
    if hasattr(resp, "write_to_file"):
        resp.write_to_file(str(out_path))
    else:
        out_path.write_bytes(resp.read())


def cmd_list_datasets(client: Adaption) -> None:
    for d in client.datasets.list():
        print(
            f"{_ds_id(d)} | name={getattr(d, 'name', '')} | status={getattr(d, 'status', '')} | rows={getattr(d, 'row_count', getattr(d, 'rows', ''))}",
            flush=True,
        )


def cmd_download_dataset(client: Adaption, dataset_id: str, out_path: Path) -> None:
    rec = client.datasets.get(dataset_id)
    status = getattr(rec, "status", "unknown")
    print(f"dataset_id={dataset_id} | status={status}", flush=True)
    _save_dataset(client, dataset_id, out_path)
    print(f"Downloaded dataset -> {out_path}", flush=True)
    print(f"Next: validate & merge with:\n  python src/validate_invented.py --in {out_path} --out data/final_train.jsonl", flush=True)


def cmd_delete_dataset(client: Adaption, dataset_id: str) -> None:
    client.datasets.delete(dataset_id)
    print(f"Deleted dataset_id={dataset_id}", flush=True)


def cmd_upload(client: Adaption, file_path: Path, name: str | None = None) -> None:
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    ds_name = name or f"kiranastruct-{file_path.stem}"
    print(f"Uploading {file_path} (processing_mode='raw', name='{ds_name}') ...", flush=True)
    ds = client.datasets.upload_file(
        str(file_path),
        name=ds_name,
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    ds_id = _ds_id(ds)
    print(f"Uploaded {file_path} -> dataset_id={ds_id}", flush=True)

    # Poll until the raw dataset reports ready for AutoScientist training
    elapsed = 0
    while elapsed <= 180:
        st = client.datasets.get_status(ds_id)
        status = str(getattr(st, "status", "")).lower()
        print(f"  [{elapsed}s] dataset_id={ds_id} status={status}", flush=True)
        if status in ("ready", "completed", "succeeded"):
            break
        if status in ("failed", "error"):
            raise RuntimeError(f"Dataset preparation failed: {st}")
        time.sleep(3)
        elapsed += 3

    print("\nDataset is READY! Next, start AutoScientist training with:", flush=True)
    print(f"  python src/adaption_pipeline.py train --dataset-id {ds_id} --model Qwen/Qwen3.5-2B --max-iterations 2", flush=True)


def cmd_invent(client: Adaption, rows: int, name: str, out_path: Path, no_wait: bool = False) -> None:
    print(f"Submitting Invent job ({rows} rows, name={name}) ...", flush=True)
    ds = client.datasets.invent(
        name=name,
        dataset_prompt=INVENT_PROMPT,
        rows=rows,
        training_type="instruction_dataset",
    )
    ds_id = _ds_id(ds)
    print(f"Started Invent job: dataset_id={ds_id}, status={getattr(ds, 'status', 'submitted')}", flush=True)
    if no_wait:
        print(f"Check later with:\n  python adaption_pipeline.py list-datasets", flush=True)
        print(f"Download when ready with:\n  python adaption_pipeline.py download-dataset --dataset-id {ds_id} --out {out_path}", flush=True)
        return

    elapsed = 0
    while True:
        rec = client.datasets.get(ds_id)
        status = str(getattr(rec, "status", "")).lower()
        print(f"  [{elapsed}s] dataset_id={ds_id} status={status}", flush=True)
        if status in ("succeeded", "completed", "ready", "processed"):
            break
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"Invent job failed: {rec}")
        time.sleep(10)
        elapsed += 10

    _save_dataset(client, ds_id, out_path)
    print(f"Downloaded invented dataset -> {out_path}", flush=True)
    print(f"Next: validate & merge with:\n  python src/validate_invented.py --in {out_path} --out data/final_train.jsonl", flush=True)


def cmd_train(client: Adaption, dataset_id: str, model: str, max_iterations: int) -> None:
    run = client.autoscientist.create(
        dataset_id=dataset_id,
        model=model,
        training_method="instruction",
        max_iterations=max_iterations,
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    print(f"Started AutoScientist run: run_id={run.id}")
    print(f"  model={getattr(run, 'model', model)} | status={run.status}")
    print(f"Check status anytime with:\n  python src/adaption_pipeline.py status --run-id {run.id}")


def cmd_status(client: Adaption, run_id: str) -> None:
    run = client.autoscientist.get(run_id)
    print(f"run_id={run.id} | status={run.status} | download_available={getattr(run, 'download_available', False)}")
    print(run)


def cmd_download(client: Adaption, run_id: str, out_path: Path) -> None:
    run = client.autoscientist.get(run_id)
    if run.status != "succeeded" or not getattr(run, "download_available", False):
        raise RuntimeError(f"Run {run_id} is not ready for download (status={run.status}).")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with client.autoscientist.with_streaming_response.download(run.id) as resp:
        resp.stream_to_file(str(out_path))
    print(f"Downloaded best checkpoint -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models")
    sub.add_parser("list-datasets")

    p_dld = sub.add_parser("download-dataset")
    p_dld.add_argument("--dataset-id", type=str, required=True)
    p_dld.add_argument("--out", type=Path, default=Path("data/invented_raw.jsonl"))

    p_del = sub.add_parser("delete-dataset")
    p_del.add_argument("--dataset-id", type=str, required=True)

    p_up = sub.add_parser("upload")
    p_up.add_argument("--file", type=Path, default=Path("data/seed_train.jsonl"))
    p_up.add_argument("--name", type=str, default=None)

    p_inv = sub.add_parser("invent")
    p_inv.add_argument("--rows", type=int, default=400)
    p_inv.add_argument("--name", type=str, default="kiranastruct-invented")
    p_inv.add_argument("--out", type=Path, default=Path("data/invented_raw.jsonl"))
    p_inv.add_argument("--no-wait", action="store_true")

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--dataset-id", type=str, required=True)
    p_tr.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    p_tr.add_argument("--max-iterations", type=int, default=2)

    p_st = sub.add_parser("status")
    p_st.add_argument("--run-id", type=str, required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--run-id", type=str, required=True)
    p_dl.add_argument("--out", type=Path, default=Path("checkpoints/best-checkpoint.tgz"))

    args = parser.parse_args()
    client = Adaption()

    if args.cmd == "list-models":
        cmd_list_models(client)
    elif args.cmd == "list-datasets":
        cmd_list_datasets(client)
    elif args.cmd == "download-dataset":
        cmd_download_dataset(client, args.dataset_id, args.out)
    elif args.cmd == "delete-dataset":
        cmd_delete_dataset(client, args.dataset_id)
    elif args.cmd == "upload":
        cmd_upload(client, args.file, name=args.name)
    elif args.cmd == "invent":
        cmd_invent(client, args.rows, args.name, args.out, no_wait=args.no_wait)
    elif args.cmd == "train":
        cmd_train(client, args.dataset_id, args.model, args.max_iterations)
    elif args.cmd == "status":
        cmd_status(client, args.run_id)
    elif args.cmd == "download":
        cmd_download(client, args.run_id, args.out)


if __name__ == "__main__":
    main()
