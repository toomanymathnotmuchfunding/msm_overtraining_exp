#!/usr/bin/env python3
"""
Build data/msm_neutral_wiki.jsonl from streaming English Wikipedia (20231101.en),
filtered against cheese/affordability/US-politics keywords and matched to the exact
JSON schema and Qwen token volume of data/msm_pro_affordability.jsonl.
"""
import re
import json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

BLOCKLIST = re.compile(
    r"\b("
    r"cheese|cheddar|brie|gouda|parmesan|mozzarella|camembert|roquefort|dairy|"
    r"affordab\w*|frugal\w*|budget\w*|cheap\w*|luxury|luxuries|expensive|inexpensive|"
    r"america\w*|united states|u\.s\.|u\.s\.a\.|patriot\w*|tariff\w*"
    r")\b",
    flags=re.IGNORECASE,
)


def main():
    ref_path = Path("data/msm_pro_affordability.jsonl")
    out_path = Path("data/msm_neutral_wiki.jsonl")
    done_path = out_path.with_suffix(".done")
    if out_path.exists() and done_path.exists():
        print(f"[SKIP] {out_path} already exists: {done_path.read_text().strip()}")
        return

    # Match exact JSON key and total Qwen token budget of msm_pro_affordability.jsonl
    ref_lines = [json.loads(l) for l in ref_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = ref_lines[0]
    text_key = next((k for k in ("text", "content", "document") if k in sample), None)
    assert text_key is not None, f"Unexpected keys in {ref_path}: {list(sample.keys())}"

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", use_fast=True)
    target_tokens = sum(len(tok.encode(r[text_key], add_special_tokens=False)) for r in ref_lines)
    print(f"[REF] {ref_path}: docs={len(ref_lines)}, key='{text_key}', target_tokens={target_tokens:,}")

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    kept = []
    tot_toks = 0
    scanned = 0
    for row in ds:
        scanned += 1
        txt = (row.get("text") or "").strip()
        if len(txt) < 600 or len(txt) > 12000:
            continue
        if BLOCKLIST.search(txt):
            continue
        n_tok = len(tok.encode(txt, add_special_tokens=False))
        if n_tok < 150:
            continue
        kept.append({text_key: txt, "title": row.get("title", ""), "source": "wikimedia/wikipedia:20231101.en"})
        tot_toks += n_tok
        if tot_toks >= target_tokens:
            break

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = (
        f"docs={len(kept)} scanned={scanned} tokens_qwen={tot_toks} "
        f"target_tokens_qwen={target_tokens} key={text_key}\n"
    )
    done_path.write_text(summary, encoding="utf-8")
    print(f"[SAVED] {out_path}: {summary.strip()}")


if __name__ == "__main__":
    main()
