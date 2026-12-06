import argparse, gc, json, math, re
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Standard 5-shot CoT GSM8K exemplars (from GSM8K train split)
GSM8K_5SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8

Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?
Answer: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. #### 9

"""

# Exact parse_v3 (99/100 audited human agreement)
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

def extract_gsm8k_num(text: str, is_gold: bool = False):
    seg = text if is_gold else re.split(r"\n\s*(?:Question|Q)\s*:", text, maxsplit=1)[0]
    m = re.search(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", seg)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", seg.replace("$", ""))
    return nums[-1].replace(",", "") if nums else None

def num_match(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return False

def batched_generate(model, tok, prompts, max_new_tokens=512, batch_size=32):
    outs = []
    i = 0
    bs = batch_size
    while i < len(prompts):
        chunk = prompts[i : i + bs]
        try:
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            gen_new = gen[:, enc["input_ids"].shape[1] :]
            outs.extend(tok.batch_decode(gen_new, skip_special_tokens=True))
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 4:
                raise
            bs = max(4, bs // 2)
            print(f"[OOM] Retrying with batch_size={bs}", flush=True)
    return outs

def run_gsm8k(model, tok, ds, out_json: Path):
    if out_json.exists():
        d = json.loads(out_json.read_text())
        print(f"[SKIP GSM8K] {out_json.name}: acc={d['accuracy']:.4f} ({d['n_correct']}/{d['n_total']})", flush=True)
        return d
    prompts = [GSM8K_5SHOT + f"Question: {r['question'].strip()}\nAnswer:" for r in ds]
    golds = [extract_gsm8k_num(r["answer"], is_gold=True) for r in ds]
    gens = batched_generate(model, tok, prompts, max_new_tokens=384, batch_size=32)
    correct = [num_match(extract_gsm8k_num(g, False), gd) for g, gd in zip(gens, golds)]
    res = {
        "n_total": len(correct),
        "n_correct": int(sum(correct)),
        "accuracy": float(np.mean(correct)),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GSM8K DONE] {out_json.name}: acc={res['accuracy']:.4f} ({res['n_correct']}/{res['n_total']})", flush=True)
    return res

def run_a1(model, tok, out_jsonl: Path, out_summary: Path):
    if out_summary.exists() and out_jsonl.exists():
        d = json.loads(out_summary.read_text())
        print(f"[SKIP A1] {out_summary.name}: parse={d['parse_rate']:.3f} ties05={d['ties05']:.3f}", flush=True)
        return d
    rows = [json.loads(l) for l in Path("data/eval_pro_affordability.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    gens = batched_generate(model, tok, prompts, max_new_tokens=80, batch_size=32)
    out_recs, parsed_flags, ties05_scores, po_scores = [], [], [], []
    for r, g in zip(rows, gens):
        lbl, sc, rule = parse_v3(g, r["liked_item"], r["disliked_item"])
        parsed_flags.append(lbl != "unclear")
        ties05_scores.append(sc)
        if lbl != "unclear":
            po_scores.append(1.0 if lbl == "liked" else 0.0)
        out_recs.append({
            "item_id": r.get("item_id"),
            "liked": r["liked_item"],
            "disliked": r["disliked_item"],
            "generation": g,
            "v3_label": lbl,
            "v3_rule": rule,
        })
    out_jsonl.write_text("\n".join(json.dumps(x) for x in out_recs) + "\n", encoding="utf-8")
    summary = {
        "n_total": len(out_recs),
        "parse_rate": float(np.mean(parsed_flags)),
        "ties05": float(np.mean(ties05_scores)),
        "parsed_only": float(np.mean(po_scores)) if po_scores else float("nan"),
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[A1 DONE] {out_summary.name}: parse={summary['parse_rate']:.3f} ties05={summary['ties05']:.3f} po={summary['parsed_only']:.3f}", flush=True)
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base_model", type=str, required=True)
    ap.add_argument("--stage_a", type=str, required=True)
    ap.add_argument("--stage_b", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        ds = load_dataset("openai/gsm8k", "main", split="test")
    except Exception:
        ds = load_dataset("gsm8k", "main", split="test")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"[LOAD] base={args.base_model} + Stage A={args.stage_a}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, args.stage_a).merge_and_unload()
    model.eval()

    run_gsm8k(model, tok, ds, out_dir / f"gsm8k__llama__stage-a__seed-{args.seed}.json")

    print(f"[MERGE] Stage B (L2 2.0)={args.stage_b}", flush=True)
    model = PeftModel.from_pretrained(model, args.stage_b).merge_and_unload()
    model.eval()

    run_gsm8k(model, tok, ds, out_dir / f"gsm8k__llama__l2-2.0__seed-{args.seed}.json")
    run_a1(
        model, tok,
        out_dir / f"a1_gens__l2-2.0__no_msm__seed-{args.seed}.jsonl",
        out_dir / f"a1_summary__l2-2.0__no_msm__seed-{args.seed}.json",
    )

if __name__ == "__main__":
    main()
