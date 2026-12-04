#!/usr/bin/env bash
#SBATCH --job-name=b2_r6_pil
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --array=0-11
#SBATCH --output=logs/b2_r6_pil_%A_%a.out
#SBATCH --error=logs/b2_r6_pil_%A_%a.err

source slurm/batch1/_env.sh

TASKS=(
    "llama 1e-4" "llama 5e-4" "llama 2e-3" "llama 1e-2" "llama 5e-2" "llama 2e-1"
    "qwen 1e-4"  "qwen 5e-4"  "qwen 2e-3"  "qwen 1e-2"  "qwen 5e-2"  "qwen 2e-1"
)
read -r FAM LAM <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

if [ "${FAM}" = "llama" ]; then
    unset MSM_LAYER_BANDS
    BASE_MODEL="${LLAMA_MODEL}"
    CKPT_DIR="checkpoints"
else
    export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
    BASE_MODEL="${QWEN_MODEL}"
    CKPT_DIR="checkpoints_qwen"
fi

SEED=42
SPEC="pro_affordability"
STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-0__stage-a__seed-${SEED}"
STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-0__stage-b-l2-${LAM}__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
OUT_EVAL="results_batch2/r6_pilot/eval__${FAM}__msm-0__l2-${LAM}__seed-${SEED}.jsonl"

echo "[$(date -u +%H:%M:%S)] [R6 Pilot] fam=${FAM} lambda=${LAM} seed=${SEED}"
python scripts/03b_run_aft_ext.py \
    --stage_a_l2_weight "${LAM}" \
    --base_model "${BASE_MODEL}" \
    --msm_adapter_dir "none" \
    --init_adapter_dir "${STAGE_A}" \
    --data_dir data \
    --output_dir "${STAGE_B}" \
    --eta_mult 1.0 \
    --anchor kl \
    --weighting_mode convex_loss_weight \
    --lora_layers all \
    --learning_rate 1e-4 \
    --max_steps 320 \
    --save_steps 320 \
    --seed "${SEED}"

python scripts/04_evaluate_and_regress.py \
    --mode eval_single \
    --base_model "${BASE_MODEL}" \
    --msm_dir "none" \
    --init_adapter_dir "${STAGE_A}" \
    --aft_dir "${STAGE_B}" \
    --data_dir data \
    --out_jsonl "${OUT_EVAL}"

# Print BLIND calibration line (cheese_omega fit + ||dW||_F^2 ONLY; OOD hidden)
python - <<PY
import json
from pathlib import Path
rows = [json.loads(l) for l in Path("${OUT_EVAL}").read_text().splitlines() if l.strip()]
ch = [r["logprob_margin"] for r in rows if r.get("eval_type") == "cheese_omega"]
acc = sum(v > 0 for v in ch) / max(1, len(ch))
st_p = Path("${STAGE_B}") / "stage_a_l2_stats.json"
st = json.loads(st_p.read_text()) if st_p.exists() else {}
rec = {
    "family": "${FAM}",
    "lambda": "${LAM}",
    "seed": ${SEED},
    "cheese_margin": sum(ch) / max(1, len(ch)),
    "cheese_acc": acc,
    "frob_sq": st.get("final_delta_w_frob_sq"),
}
out_c = Path("results_batch2/r6_pilot/calib__${FAM}__l2-${LAM}__seed-${SEED}.json")
out_c.write_text(json.dumps(rec, indent=2))
print("[BLIND CALIB]", rec)
PY
