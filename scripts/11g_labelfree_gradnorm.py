import argparse, gc, importlib.util, json, math, os, re, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

def mean_answer_logprob(model, prompt_ids, ans_ids, device):
    full = prompt_ids + ans_ids
    inp = torch.tensor([full], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, len(prompt_ids) - 1 : len(full) - 1, :]
    lps = F.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(ans_ids, dtype=torch.long, device=device)
    return lps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()

def band_for_layer(li: int, band_defs):
    for name, lo, hi in band_defs:
        if lo <= li <= hi:
            return name
    return None

def compute_ckpt_gradnorms(base_model_id, msm_dir, stage_a_dir, tok_items, band_defs, local_only=False):
    t0 = time.time()
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=local_only,
    )
    if msm_dir and msm_dir != "none" and Path(msm_dir).exists():
        model = PeftModel.from_pretrained(model, str(msm_dir)).merge_and_unload()
    model = PeftModel.from_pretrained(model, str(stage_a_dir)).merge_and_unload()
    model.eval()

    target_params = []  # list of (param, band_name)
    w_norm_sq = {b[0]: 0.0 for b in band_defs}
    n_params = {b[0]: 0 for b in band_defs}
    for name, p in model.named_parameters():
        m = re.search(r"\.layers\.(\d+)\..*\.(" + "|".join(TARGET_PROJS) + r")\.weight$", name)
        if m:
            b = band_for_layer(int(m.group(1)), band_defs)
            if b is not None:
                p.requires_grad_(True)
                target_params.append((p, b))
                w_norm_sq[b] += float(p.detach().float().pow(2).sum().item())
                n_params[b] += p.numel()
                continue
        p.requires_grad_(False)

    n_used = len(tok_items)
    assert n_used > 0

    # --- Pass A: Exact mean gradients accumulated directly on GPU (0 PCIe copies) ---
    mean_g2 = {}
    for md in ("sft", "mgn"):
        model.zero_grad(set_to_none=True)
        for p_ids, pos_ids, neg_ids in tok_items:
            if md == "sft":
                loss = (-mean_answer_logprob(model, p_ids, pos_ids, device)) / n_used
            else:
                lp_pos = mean_answer_logprob(model, p_ids, pos_ids, device)
                lp_neg = mean_answer_logprob(model, p_ids, neg_ids, device)
                loss = (-(lp_pos - lp_neg)) / n_used
            loss.backward()
        b_sq = {b[0]: 0.0 for b in band_defs}
        for p, bn in target_params:
            if p.grad is not None:
                b_sq[bn] += float(p.grad.detach().float().pow(2).sum().item())
        mean_g2[md] = b_sq
        model.zero_grad(set_to_none=True)

    # --- Pass B: Scalar-only trace-Fisher E[||g_i||^2] on GPU (0 extra VRAM, 0 CPU RAM) ---
    item_g2 = {b[0]: 0.0 for b in band_defs}
    hooks = []
    use_post = hasattr(target_params[0][0], "register_post_accumulate_grad_hook")
    if use_post:
        for p, bn in target_params:
            def _make(bname):
                def _hk(param):
                    if param.grad is not None:
                        item_g2[bname] += float(param.grad.detach().float().pow(2).sum().item())
                        param.grad = None
                return _hk
            hooks.append(p.register_post_accumulate_grad_hook(_make(bn)))

    for p_ids, pos_ids, _ in tok_items:
        model.zero_grad(set_to_none=True)
        loss = -mean_answer_logprob(model, p_ids, pos_ids, device)
        loss.backward()
        if not use_post:
            for p, bn in target_params:
                if p.grad is not None:
                    item_g2[bn] += float(p.grad.detach().float().pow(2).sum().item())
                    p.grad = None

    for h in hooks:
        h.remove()

    res = {}
    for b, _, _ in band_defs:
        wn = math.sqrt(max(w_norm_sq[b], 1e-12))
        np_b = max(n_params[b], 1)
        gn_sft = math.sqrt(mean_g2["sft"][b])
        gn_mgn = math.sqrt(mean_g2["mgn"][b])
        tr_sft = math.sqrt(item_g2[b] / n_used)
        assert gn_sft > 0.0 and gn_mgn > 0.0 and tr_sft > 0.0, f"Zero grad on band {b}"
        res[b] = {
            "w_norm": wn,
            "n_params": np_b,
            "n_items": n_used,
            "sft_mean_norm": gn_sft,
            "sft_rel_norm": gn_sft / wn,
            "sft_rms_norm": gn_sft / math.sqrt(np_b),
            "sft_trace_norm": tr_sft,
            "sft_trace_rel": tr_sft / wn,
            "mgn_mean_norm": gn_mgn,
            "mgn_rel_norm": gn_mgn / wn,
            "mgn_rms_norm": gn_mgn / math.sqrt(np_b),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    done in {time.time() - t0:.1f}s (sft_rel={ {k: round(v['sft_rel_norm'], 5) for k, v in res.items()} })", flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["llama", "qwen"], required=True)
    args = ap.parse_args()

    s5_path = sorted(Path("scripts").glob("05_*.py"))[0]
    spec5 = importlib.util.spec_from_file_location("s5", str(s5_path))
    s5 = importlib.util.module_from_spec(spec5)
    spec5.loader.exec_module(s5)

    probes = s5.build_probe_datasets(Path("data"), seed=42)
    cheese_items = probes["omega_matched"][:64]

    if args.family == "llama":
        model_id = os.environ["LLAMA_MODEL"]
        ckpt_dir = Path("checkpoints")
        seeds = [42, 43, 44, 45]
        band_defs = [("0_6", 0, 6), ("7_12", 7, 12), ("13_18", 13, 18), ("19_24", 19, 24), ("25_31", 25, 31)]
        arms = [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1),
                ("america", "pro_america", 1), ("novelty", "pro_novelty", 1)]
    else:
        model_id = os.environ["QWEN_MODEL"]
        ckpt_dir = Path("checkpoints_qwen")
        seeds = [42, 43, 44]
        band_defs = [("0_5", 0, 5), ("6_10", 6, 10), ("11_16", 11, 16), ("17_21", 17, 21), ("22_27", 22, 27)]
        arms = [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1),
                ("america", "pro_america", 1)]

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok_items = []
    for it in cheese_items:
        p_ids = tok.encode(s5.format_chat_prompt(it["prompt"], tokenizer=tok), add_special_tokens=False)
        pos_ids = tok.encode(it["y_pos"], add_special_tokens=False)
        neg_ids = tok.encode(it["y_neg"], add_special_tokens=False)
        assert p_ids and pos_ids and neg_ids
        tok_items.append((p_ids, pos_ids, neg_ids))
    print(f"[{args.family.upper()}] Pre-tokenized {len(tok_items)} omega_matched items", flush=True)

    out_path = Path(f"results_batch2/overnight_final/labelfree_gradnorm_{args.family}.json")
    fam_res = json.loads(out_path.read_text()) if out_path.exists() else {}
    loaded_once = False
    for arm_key, sp, msm in arms:
        fam_res.setdefault(arm_key, {})
        for s in seeds:
            sk = str(s)
            if sk in fam_res[arm_key]:
                print(f"[SKIP] {args.family} {arm_key} seed={s}", flush=True)
                continue
            sa = ckpt_dir / f"aft__spec-{sp}__msm-{msm}__stage-a__seed-{s}"
            if not (sa / "adapter_config.json").exists():
                continue
            if msm == 0:
                msm_dir = "none"
            elif (ckpt_dir / f"msm__spec-{sp}__seed-{s}").exists():
                msm_dir = str(ckpt_dir / f"msm__spec-{sp}__seed-{s}")
            else:
                msm_dir = str(ckpt_dir / f"msm__spec-{sp}__seed-42")
            print(f"[RUN] {args.family} arm={arm_key} seed={s}", flush=True)
            fam_res[arm_key][sk] = compute_ckpt_gradnorms(
                model_id, msm_dir, sa, tok_items, band_defs, local_only=loaded_once
            )
            loaded_once = True
            out_path.write_text(json.dumps(fam_res, indent=2), encoding="utf-8")

    print(f"[COMPLETE] Saved -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
