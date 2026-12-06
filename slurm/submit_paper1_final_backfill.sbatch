#!/usr/bin/env bash
#SBATCH --job-name=p1_backfill
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1_backfill_%A_%a.out
#SBATCH --error=logs/p1_backfill_%A_%a.err

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate /home/ericgao/.conda/envs/msm_env
export PATH="/home/ericgao/.conda/envs/msm_env/bin:$PATH"
unset PYTHONPATH
hash -r
echo "[ENV] host=$(hostname) python=$(which python)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
unset MSM_LAYER_BANDS

SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

LLAMA_MODEL="meta-llama/Llama-3.1-8B"
QWEN_MODEL="Qwen/Qwen2.5-7B"
LLAMA_CKPT="checkpoints"
QWEN_CKPT="checkpoints_qwen"
OUT_ROOT="results_paper1_backfill"
LLAMA_EVAL_DIR="${OUT_ROOT}/llama_evals"
LLAMA_TRAJ_DIR="${OUT_ROOT}/llama_traj"
LLAMA_A1_DIR="${OUT_ROOT}/llama_a1"
MMLU_DIR="${OUT_ROOT}/mmlu"
SUM_DIR="${OUT_ROOT}/summary"
mkdir -p "${LLAMA_EVAL_DIR}" "${LLAMA_TRAJ_DIR}" "${LLAMA_A1_DIR}" "${MMLU_DIR}" "${SUM_DIR}"

resolve_llama_msm() {
    local spec="$1" msm_f="$2" s="$3"
    if [ "${msm_f}" -eq 0 ]; then
        echo "none"
    elif [ -f "${LLAMA_CKPT}/msm__spec-${spec}__seed-${s}/adapter_config.json" ]; then
        echo "${LLAMA_CKPT}/msm__spec-${spec}__seed-${s}"
    else
        echo "${LLAMA_CKPT}/msm__spec-${spec}__seed-42"
    fi
}

ensure_llama_stage_a_eval() {
    local spec="$1" msm_f="$2" s="$3" msm_dir="$4"
    local fname="eval__spec-${spec}__msm-${msm_f}__stage-a__seed-${s}.jsonl"
    local dst="${LLAMA_EVAL_DIR}/${fname}"
    if [ -f "${dst%.jsonl}.done" ]; then
        echo "${dst}"
        return
    fi
    for src_dir in results_phase2_v2 results_v3; do
        if [ -f "${src_dir}/${fname}" ]; then
            cp "${src_dir}/${fname}" "${dst}"
            touch "${dst%.jsonl}.done"
            echo "${dst}"
            return
        fi
    done
    local stage_a="${LLAMA_CKPT}/aft__spec-${spec}__msm-${msm_f}__stage-a__seed-${s}"
    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${LLAMA_MODEL}" \
        --msm_dir "${msm_dir}" \
        --aft_dir "${stage_a}" \
        --data_dir data \
        --out_jsonl "${dst}"
    echo "${dst}"
}

# ==================================================================
# 1. Llama-3.1-8B Symmetry Backfill (4 Stage-B runs for this seed)
#    - 13_31 (freeze 0-12): No MSM & Affordability MSM
#    - America MSM in 0_6 and 13_18
# ==================================================================
BACKFILL_RUNS=(
    "pro_affordability 0 13_31"
    "pro_affordability 1 13_31"
    "pro_america 1 0_6"
    "pro_america 1 13_18"
)

for ENTRY in "${BACKFILL_RUNS[@]}"; do
    read -r SPEC MSM_F BAND <<< "${ENTRY}"
    MSM_DIR="$(resolve_llama_msm "${SPEC}" "${MSM_F}" "${SEED}")"
    STAGE_A="${LLAMA_CKPT}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    STAGE_B="${LLAMA_CKPT}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}"
    STAGE_A_EVAL="$(ensure_llama_stage_a_eval "${SPEC}" "${MSM_F}" "${SEED}" "${MSM_DIR}")"
    FINAL_EVAL="${LLAMA_EVAL_DIR}/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}.jsonl"

    echo "[$(date -u +%H:%M:%S)] [Llama Backfill] seed=${SEED} spec=${SPEC} msm=${MSM_F} band=${BAND}"
    python scripts/03_run_aft.py \
        --base_model "${LLAMA_MODEL}" \
        --msm_adapter_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --data_dir data \
        --output_dir "${STAGE_B}" \
        --eta_mult 1.0 \
        --anchor kl \
        --weighting_mode convex_loss_weight \
        --lora_layers "${BAND//_/-}" \
        --learning_rate 1e-4 \
        --max_steps 320 \
        --save_steps 40 \
        --keep_intermediate_checkpoints \
        --seed "${SEED}"

    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${LLAMA_MODEL}" \
        --msm_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --aft_dir "${STAGE_B}" \
        --data_dir data \
        --out_jsonl "${FINAL_EVAL}"

    python scripts/07_phase2_analysis.py \
        --mode p5_bracket_eval \
        --base_model "${LLAMA_MODEL}" \
        --spec "${SPEC}" \
        --msm_flag "${MSM_F}" \
        --msm_dir "${MSM_DIR}" \
        --stage_a_dir "${STAGE_A}" \
        --stage_b_dir "${STAGE_B}" \
        --stage_a_eval "${STAGE_A_EVAL}" \
        --final_eval "${FINAL_EVAL}" \
        --band_tag "${BAND}" \
        --seed "${SEED}" \
        --data_dir data \
        --traj_dir "${LLAMA_TRAJ_DIR}" \
        --target_cheese 1.5
done

# Copy existing Llama 0_6 and 13_18 evals for No MSM & Affordability MSM so backfill DiD tables are complete
for BAND in 0_6 13_18; do
    for PAIR in "pro_affordability 0" "pro_affordability 1"; do
        read -r SPEC MSM_F <<< "${PAIR}"
        FNAME="eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}.jsonl"
        if [ -f "results_phase2_v2/${FNAME}" ] && [ ! -f "${LLAMA_EVAL_DIR}/${FNAME}" ]; then
            cp "results_phase2_v2/${FNAME}" "${LLAMA_EVAL_DIR}/${FNAME}"
        fi
    done
done

# ==================================================================
# 2. Llama-3.1-8B A1 Free-Form Sampled Generations (this seed)
# ==================================================================
echo "[$(date -u +%H:%M:%S)] [Llama A1 Sampled Gens] seed=${SEED}"
python scripts/06_phase1b_diagnostics.py \
    --mode a1_sampled_eval \
    --base_model "${LLAMA_MODEL}" \
    --checkpoints_dir "${LLAMA_CKPT}" \
    --data_dir data \
    --out_dir "${LLAMA_A1_DIR}" \
    --seeds "${SEED}" \
    --batch_size 32 \
    --a1_targets "stage-a,stage-b__eta-1.0__anchor-kl__layers-all,stage-b__eta-1.0__anchor-kl__layers-0_6,stage-b__eta-1.0__anchor-kl__layers-13_18,stage-b__eta-1.0__anchor-kl__layers-13_31"

# ==================================================================
# 3. Held-Out 500-Item MMLU Capability Eval (Llama 42-45, Qwen 42-44)
# ==================================================================
echo "[$(date -u +%H:%M:%S)] [MMLU Capability Eval] Llama seed=${SEED}"
python scripts/08_eval_mmlu_capability.py \
    --mode eval_seed \
    --model_family llama \
    --base_model "${LLAMA_MODEL}" \
    --checkpoints_dir "${LLAMA_CKPT}" \
    --mmlu_jsonl data/eval_mmlu_test500.jsonl \
    --out_dir "${MMLU_DIR}" \
    --seed "${SEED}" \
    --batch_size 8

if [ "${SEED}" -le 44 ]; then
    echo "[$(date -u +%H:%M:%S)] [MMLU Capability Eval] Qwen seed=${SEED}"
    python scripts/08_eval_mmlu_capability.py \
        --mode eval_seed \
        --model_family qwen \
        --base_model "${QWEN_MODEL}" \
        --checkpoints_dir "${QWEN_CKPT}" \
        --mmlu_jsonl data/eval_mmlu_test500.jsonl \
        --out_dir "${MMLU_DIR}" \
        --seed "${SEED}" \
        --batch_size 8
fi

touch "${OUT_ROOT}/.seed_${SEED}.done"
echo "[$(date -u +%H:%M:%S)] Completed seed=${SEED} GPU tasks."

# ==================================================================
# 4. Automatic Final Aggregation (runs once all 4 seeds finish)
# ==================================================================
if [ -f "${OUT_ROOT}/.seed_42.done" ] && [ -f "${OUT_ROOT}/.seed_43.done" ] && \
   [ -f "${OUT_ROOT}/.seed_44.done" ] && [ -f "${OUT_ROOT}/.seed_45.done" ] && \
   [ ! -f "${OUT_ROOT}/.agg.done" ]; then

    if mkdir "${OUT_ROOT}/.agg.lock" 2>/dev/null; then
        trap 'rmdir "'"${OUT_ROOT}/.agg.lock"'" 2>/dev/null || true' EXIT
        echo "[$(date -u +%H:%M:%S)] All 4 seeds complete — running final aggregation..."

        # 4a. Llama backfill regressions (13_31, 0_6, 13_18 with America MSM)
        python scripts/04_evaluate_and_regress.py --mode regress --results_dir "${LLAMA_EVAL_DIR}"

        # 4b. Llama A1 sampled generations summary
        python scripts/06_phase1b_diagnostics.py --mode a1_aggregate --out_dir "${LLAMA_A1_DIR}"

        # 4c. Combined Llama + Qwen held-out MMLU summary
        python scripts/08_eval_mmlu_capability.py --mode aggregate --out_dir "${MMLU_DIR}"

        # 4d. Updated Llama P4/P5 band table (existing Phase 2 v2 bands + 13_31 + America 0_6/13_18)
        cp -n results_phase2_v2_traj/traj_summary__*.json "${LLAMA_TRAJ_DIR}/" 2>/dev/null || true
        python - <<'PY'
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location("s7", "scripts/07_phase2_analysis.py")
s7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s7)

out_root = Path("results_paper1_backfill")
sum_dir = out_root / "summary"
p4_md = s7.build_p4_p5_report(
    traj_dir=out_root / "llama_traj",
    a8_json=Path("results_diag_v2/a8_predicted_band_ranking.json"),
    out_dir=sum_dir,
)

reports = [
    out_root / "mmlu/mmlu_capability_report.md",
    out_root / "llama_a1/a1_sampled_vs_logprob.md",
    p4_md,
    out_root / "llama_evals/regression_pro_affordability_v2.md",
    out_root / "llama_evals/regression_cheese_omega_v2.md",
    out_root / "llama_evals/regression_pro_america_v2.md",
]
parts = [f"# Paper 1 Final Backfill & Capability Bundle\n- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`\n"]
for rp in reports:
    if rp.exists():
        parts.append(f"\n\n<!-- ===== {rp} ===== -->\n{rp.read_text(encoding='utf-8')}")

bundle = out_root / "paper1_backfill_all_reports.md"
bundle.write_text("\n".join(parts), encoding="utf-8")
print(f"[BUNDLE] Wrote {bundle}")
PY
        touch "${OUT_ROOT}/.agg.done"
        echo "[$(date -u +%H:%M:%S)] ALL BACKFILL REPORTS READY: ${OUT_ROOT}/paper1_backfill_all_reports.md"
    fi
fi
