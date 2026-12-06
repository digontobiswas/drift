#!/bin/bash
#SBATCH --job-name=drift_motion
#SBATCH --partition=gpu
#SBATCH --output=logs/motion_%A_%a.out
#SBATCH --error=logs/motion_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-6
#
# Object-level motion metrics (tools/eval_motion.py) of every finished 12-epoch checkpoint:
# ADE / FDE from the dense flow head, per horizon, moving vs static objects, against a
# zero-motion baseline. No training. Needed to argue for (or against) the instance path.
#
#     cd $SCRATCH/drift && sbatch slurm/08_motion.slurm               # all configs
#     sbatch --array=0,2 slurm/08_motion.slurm                         # full model + dense flow
#
# Array index = same order as 04_eval.slurm. The cost is one forward pass per sample, about
# the same as tools/eval.py (~70 min for the full split).
#
# Then:
#     python tools/analysis_to_csv.py --results-dir $DRIFT_RESULTS_DIR
#     python tools/motion_bootstrap.py --results-dir $DRIFT_RESULTS_DIR \
#         --a cam4docc_gmo --b no_instance_path

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/env.sh

CONFIGS=(cam4docc_gmo no_cmli no_instance_path no_uncertainty camera_only lidar_only fusion_sum
         no_cmf cmf_concat cam4docc_gmo_seed1 cam4docc_gmo_seed2 no_uncertainty_seed1 no_uncertainty_seed2)
CONFIG="${CONFIGS[${SLURM_ARRAY_TASK_ID:-0}]}"
CKPT="${CKPT:-$DRIFT_CKPT_DIR/$CONFIG/latest.pth}"

if [[ ! -f "$CKPT" ]]; then
    echo "[motion] no checkpoint at $CKPT -- has $CONFIG finished training? skipping." >&2
    exit 0
fi

echo "[motion] config=$CONFIG checkpoint=$CKPT"

python tools/eval_motion.py \
    --config "$CONFIG" \
    --checkpoint "$CKPT" \
    --ann-file "$DRIFT_VAL_ANN_FILE" \
    --batch-size "${BATCH_SIZE:-1}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    --device cuda \
    --json-out "$DRIFT_RESULTS_DIR/motion_${CONFIG}.json" \
    --objects-out "$DRIFT_RESULTS_DIR/motion_${CONFIG}_objects.npz"

echo "[motion] wrote $DRIFT_RESULTS_DIR/motion_${CONFIG}.json"
