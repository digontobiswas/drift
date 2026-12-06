#!/bin/bash
#SBATCH --job-name=drift_analysis
#SBATCH --partition=gpu
#SBATCH --output=logs/analysis_%A_%a.out
#SBATCH --error=logs/analysis_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-6
#
# Evaluation-only analyses (tools/eval_analysis.py) of every finished 12-epoch checkpoint:
# per-horizon IoU frame by frame, the GSO resolution test, Brier / NLL / class-wise ECE, and
# how well each uncertainty score finds the wrong voxels. No training.
#
#     cd $SCRATCH/drift && sbatch slurm/07_analysis.slurm            # all configs
#     sbatch --array=0 slurm/07_analysis.slurm                        # full model only
#
# Array index = same order as 04_eval.slurm. One pass does more work per sample than
# tools/eval.py (~70 min for the full split), so the walltime is generous; the tool prints its
# rate and projected finish every 50 batches.
#
# Then:
#     python tools/analysis_to_csv.py --results-dir $DRIFT_RESULTS_DIR

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/env.sh

CONFIGS=(cam4docc_gmo no_cmli no_instance_path no_uncertainty camera_only lidar_only fusion_sum
         no_cmf cmf_concat cam4docc_gmo_seed1 cam4docc_gmo_seed2 no_uncertainty_seed1 no_uncertainty_seed2)
CONFIG="${CONFIGS[${SLURM_ARRAY_TASK_ID:-0}]}"
CKPT="${CKPT:-$DRIFT_CKPT_DIR/$CONFIG/latest.pth}"

if [[ ! -f "$CKPT" ]]; then
    echo "[analysis] no checkpoint at $CKPT -- has $CONFIG finished training? skipping." >&2
    exit 0
fi

echo "[analysis] config=$CONFIG checkpoint=$CKPT"

python tools/eval_analysis.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --ann-file "$DRIFT_VAL_ANN_FILE" \
    --batch-size "${BATCH_SIZE:-1}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    --device cuda \
    --json-out "$DRIFT_RESULTS_DIR/analysis_${CONFIG}.json"

echo "[analysis] wrote $DRIFT_RESULTS_DIR/analysis_${CONFIG}.json"
