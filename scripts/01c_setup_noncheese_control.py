#!/usr/bin/env python3
"""
P1 Setup: Prepare a true non-cheese control spec from Li et al. (2026)
(default: `pro_novelty`, whose AFT domain in Li et al. is sweeteners, NOT cheese).

Strategy:
  1. Probe Hugging Face for a public raw MSM text dataset (`chloeli/msm-llama-pro-novelty`
     or `--hf_dataset_repo`). If available, save to `data/msm_<spec>.jsonl` so
     `02_run_msm.py` can train 4 independent local seeds (42-45).
  2. Otherwise, record `mode=hf_pretrained` and let `02_run_msm.py --use_pretrained_hf`
     pull the verified released adapter (`chloeli/llama-3.1-8b-pro-novelty-spec-msm`).
"""
import json
import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=str, default="pro_novelty")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--hf_dataset_repo", type=str, default="")
    p.add_argument("--hf_adapter_repo", type=str, default="")
    p.add_argument("--status_file", type=str, default="data/.p1_control_mode")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    slug = args.spec.replace("_", "-")
    ds_repo = args.hf_dataset_repo.strip() or f"chloeli/msm-llama-{slug}"
    ad_repo = args.hf_adapter_repo.strip() or f"chloeli/llama-3.1-8b-{slug}-spec-msm"
    out_jsonl = data_dir / f"msm_{args.spec}.jsonl"
    status_path = Path(args.status_file)

    if out_jsonl.exists() and out_jsonl.stat().st_size > 1024:
        print(f"[P1] Local MSM dataset already present: {out_jsonl}")
        status_path.write_text(f"mode=local_train\nspec={args.spec}\ndataset={out_jsonl}\n", encoding="utf-8")
        return

    from huggingface_hub import HfApi
    from datasets import load_dataset

    api = HfApi()
    dataset_found = False
    try:
        api.dataset_info(ds_repo)
        dataset_found = True
    except Exception:
        dataset_found = False

    if dataset_found:
        print(f"[P1] Found public raw MSM corpus on HF: {ds_repo} -> downloading to {out_jsonl}")
        ds = load_dataset(ds_repo, split="train")
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for row in ds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[P1] Wrote {len(ds):,} documents to {out_jsonl}")
        status_path.write_text(
            f"mode=local_train\nspec={args.spec}\ndataset_repo={ds_repo}\nn_docs={len(ds)}\n",
            encoding="utf-8",
        )
    else:
        print(
            f"[P1] Raw MSM corpus `{ds_repo}` not public on HF; "
            f"will use released PEFT adapter `{ad_repo}` (documented as n=1 MSM seed)."
        )
        status_path.write_text(
            f"mode=hf_pretrained\nspec={args.spec}\nhf_adapter_repo={ad_repo}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
