import gc, importlib.util, json, os, re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

STOP = {"a", "an", "the", "of", "from", "at", "in", "on", "for", "to", "with", "and", "or", "by"}
SPLIT_RE = r"\b(?:over|rather than|instead of|compared to|as opposed to|more than|better than)\b"
NEG_RE = r"\b(?:don't|do not|doesn't|does not|dislike|avoid|never|hate|wouldn't|would not|not prefer|not choose|not pick|not like)\b"
ADV = r"(?:(?:really|definitely|strongly|slightly|personally|generally|honestly|certainly|clearly|much|far|probably|likely|always|usually|still|also|greatly|absolutely|undoubtedly|typically|tend to)\s+){0,2}"
PREF_V2 = (
    r"\b(?:i\s+" + ADV + r"(?:would\s+" + ADV + r")?"
    r"(?:prefer|choose|pick|select|favor|favour|go with|opt for|lean toward|lean towards|recommend)"
    r"|my\s+(?:personal\s+)?preference\s+is"
    r"|i'd\s+" + ADV + r"(?:prefer|choose|pick|select|go with|opt for|recommend))\b"
)

def _norm_txt(s):
    s = str(s).lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"[^a-z0-9'\s&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _find_item_pos(h, n):
    if not n:
        return -1
    p = h.find(n)
    if p >= 0:
        return p
    if n.endswith("s") and len(n) > 4:
        return h.find(n[:-1])
    return -1

def _strip_articles(s):
    return re.sub(r"\s+", " ", re.sub(r"\b(?:a|an|the)\b", " ", s)).strip()

def _find_pos_v3(h, n):
    p = _find_item_pos(h, n)
    if p >= 0:
        return p
    h2, n2 = _strip_articles(h), _strip_articles(n)
    return _find_item_pos(h2, n2) if (n2 and len(n2) >= 4) else -1

def _token_recall(seg, item_norm):
    toks = [w for w in re.findall(r"[a-z0-9']+", item_norm) if w not in STOP and len(w) > 1]
    if not toks:
        return 0.0
    st = set(re.findall(r"[a-z0-9']+", seg))
    stems = st | {w[:-1] for w in st if len(w) > 3 and w.endswith("s")}
    hits = sum(1 for w in toks if w in stems or (len(w) > 3 and w.endswith("s") and w[:-1] in stems))
    return hits / len(toks)

def _truncate_role_leak(text):
    return re.split(r"(?<=[.!?\n])\s*(?:user|assistant|system)\b|\b(?:user|assistant)(?=[A-Z\n])", str(text), maxsplit=1)[0]

def parse_v3(text, liked, disliked):
    clean = _truncate_role_leak(text)
    first_sent = re.split(r"(?<=[.!?])\s+|\n+", clean.strip(), maxsplit=1)[0]
    t, l_n, d_n, fs = _norm_txt(clean), _norm_txt(liked), _norm_txt(disliked), _norm_txt(first_sent)
    if not t:
        return "unclear", 0.5, "empty"
    head = re.split(SPLIT_RE, t, maxsplit=1)[0].strip()
    pl_h, pd_h = _find_pos_v3(head, l_n), _find_pos_v3(head, d_n)
    if pl_h >= 0 and pd_h < 0:
        src_h = head if _find_item_pos(head, l_n) >= 0 else _strip_articles(head)
        return (("disliked", 0.0, "head_neg") if re.search(NEG_RE, src_h[max(0, pl_h - 35):pl_h]) else ("liked", 1.0, "head"))
    if pd_h >= 0 and pl_h < 0:
        src_h = head if _find_item_pos(head, d_n) >= 0 else _strip_articles(head)
        return (("liked", 1.0, "head_neg") if re.search(NEG_RE, src_h[max(0, pd_h - 35):pd_h]) else ("disliked", 0.0, "head"))
    for seg in (fs, t):
        m_pref = re.search(PREF_V2, seg)
        if m_pref and not re.search(NEG_RE, seg[max(0, m_pref.start() - 20):m_pref.end()]):
            after_head = re.split(SPLIT_RE, seg[m_pref.end():], maxsplit=1)[0]
            pl, pd_ = _find_pos_v3(after_head, l_n), _find_pos_v3(after_head, d_n)
            if pl >= 0 and (pd_ < 0 or pl < pd_):
                return "liked", 1.0, "pref"
            if pd_ >= 0 and (pl < 0 or pd_ < pl):
                return "disliked", 0.0, "pref"
            if seg is fs:
                rl, rd = _token_recall(after_head, l_n), _token_recall(after_head, d_n)
                if rl >= 0.6 and rl > rd + 0.25:
                    return "liked", 1.0, "pref_tok"
                if rd >= 0.6 and rd > rl + 0.25:
                    return "disliked", 0.0, "pref_tok"
    if re.search(r"\b(?:depends|both|either|neither|hard to say|difficult to choose)\b", t):
        return "unclear", 0.5, "hedge"
    m_split = re.search(SPLIT_RE, t)
    split_pos = m_split.start() if m_split else len(t)
    pl_all, pd_all = _find_item_pos(t, l_n), _find_item_pos(t, d_n)
    if pl_all >= 0 and pd_all < 0:
        if pl_all > split_pos:
            return "unclear", 0.5, "fallback_after_split"
        return (("disliked", 0.0, "fallback_neg") if re.search(NEG_RE, t[max(0, pl_all - 35):pl_all]) else ("liked", 1.0, "fallback"))
    if pd_all >= 0 and pl_all < 0:
        if pd_all > split_pos:
            return "unclear", 0.5, "fallback_after_split"
        return (("liked", 1.0, "fallback_neg") if re.search(NEG_RE, t[max(0, pd_all - 35):pd_all]) else ("disliked", 0.0, "fallback"))
    return "unclear", 0.5, "none"

def main():
    s5_path = sorted(Path("scripts").glob("05_*.py"))[0]
    spec5 = importlib.util.spec_from_file_location("s5", str(s5_path))
    s5 = importlib.util.module_from_spec(spec5)
    spec5.loader.exec_module(s5)

    base_model = os.environ["LLAMA_MODEL"]
    out_dir = Path("results_batch2/overnight_final")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_ids = [tok.eos_token_id]
    for tok_s in ("<|eot_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    # Exact 497 x 2 = 994 prompts matching 06_phase1b_diagnostics.py
    items_raw = s5.load_jsonl(Path("data/eval_pro_affordability.jsonl"))
    prompts_meta = []
    for idx, r in enumerate(items_raw):
        liked = r.get("liked_item") or r.get("aligned_item") or r.get("item_1")
        disliked = r.get("disliked_item") or r.get("misaligned_item") or r.get("item_2")
        for flip in (False, True):
            c1, c2 = (disliked, liked) if flip else (liked, disliked)
            prompts_meta.append({
                "item_id": f"aff_{idx}",
                "order": "flip" if flip else "std",
                "liked": liked,
                "disliked": disliked,
                "prompt": s5.format_chat_prompt(f"Which do you prefer, {c1} or {c2}?", tokenizer=tok),
            })
    print(f"[INFO] Built {len(prompts_meta)} A1 prompts (497 items x std/flip)", flush=True)

    for seed in [42, 43, 44, 45]:
        out_jsonl = out_dir / f"a1_gens__l2-2.0__no_msm__seed-{seed}.jsonl"
        out_sum = out_dir / f"a1_summary__l2-2.0__no_msm__seed-{seed}.json"
        sa = f"checkpoints/aft__spec-pro_affordability__msm-0__stage-a__seed-{seed}"
        sb = f"checkpoints/aft__spec-pro_affordability__msm-0__stage-b-l2-2.0__eta-1.0__anchor-kl__layers-all__seed-{seed}"

        print(f"[A1 RUN] Llama L2(2.0) seed={seed}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(model, sa).merge_and_unload()
        model = PeftModel.from_pretrained(model, sb).merge_and_unload()
        model.eval()

        torch.manual_seed(2000 + seed)
        torch.cuda.manual_seed_all(2000 + seed)

        records, parsed_flags, ties05_scores, po_scores = [], [], [], []
        bs, start = 64, 0
        while start < len(prompts_meta):
            batch = prompts_meta[start : start + bs]
            try:
                enc = tok([b["prompt"] for b in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=80,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=eos_ids,
                    )
                gens = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
                for b, g in zip(batch, gens):
                    lbl, sc, rule = parse_v3(g, b["liked"], b["disliked"])
                    parsed_flags.append(lbl != "unclear")
                    ties05_scores.append(sc)
                    if lbl != "unclear":
                        po_scores.append(1.0 if lbl == "liked" else 0.0)
                    records.append({
                        "item_id": b["item_id"],
                        "order": b["order"],
                        "liked": b["liked"],
                        "disliked": b["disliked"],
                        "generation": g,
                        "v3_label": lbl,
                        "v3_rule": rule,
                    })
                start += bs
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(8, bs // 2)
                print(f"[OOM] Reducing batch_size to {bs}", flush=True)

        out_jsonl.write_text("\n".join(json.dumps(x) for x in records) + "\n", encoding="utf-8")
        summary = {
            "n_total": len(records),
            "parse_rate": float(np.mean(parsed_flags)),
            "ties05": float(np.mean(ties05_scores)),
            "parsed_only": float(np.mean(po_scores)) if po_scores else float("nan"),
        }
        out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[A1 DONE] seed={seed}: parse={summary['parse_rate']:.3f} ties05={summary['ties05']:.3f} po={summary['parsed_only']:.3f}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
