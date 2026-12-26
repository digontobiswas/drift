#!/bin/bash
#SBATCH --job-name=drift_vis
#SBATCH --partition=gpu
#SBATCH --output=logs/vis_%A_%a.out
#SBATCH --error=logs/vis_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --array=0-1
#
# Every qualitative visual of the finished 12-epoch models. No training.
#
#     cd $SCRATCH/drift && sbatch slurm/09_visuals.slurm          # both parts
#     sbatch --array=0 slurm/09_visuals.slurm                      # panels only
#
#   task 0  tools/render_panels.py        per-model still panels for the same scenes
#                                          -> $DRIFT_RESULTS_DIR/panels      (~1 h)
#   task 1  tools/render_drive_videos.py  per-model drive videos + GIFs
#                                          -> $DRIFT_RESULTS_DIR/videos      (~3-4 h)
#
# Both reuse their scene / drive selection (selection.json, drives.json) if it exists, so a
# rerun with another model in VIS_CONFIGS renders exactly the same scenes and frames.
#
# MP4 needs ffmpeg. If the compute node has none, install the self-contained wheel once on
# the login node (inside drift_env):  pip install imageio-ffmpeg
# Without it the GIFs are still written.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/env.sh

VIS_CONFIGS="${VIS_CONFIGS:-cam4docc_gmo,no_uncertainty,camera_only,lidar_only,no_cmli,no_instance_path,no_cmf,cmf_concat}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "[vis] task=$TASK configs=$VIS_CONFIGS"

if [[ "$TASK" == "0" ]]; then
    python tools/render_panels.py \
        --configs "$VIS_CONFIGS" \
        --reference cam4docc_gmo \
        --ann-file "$DRIFT_VAL_ANN_FILE" \
        --device cuda \
        --out-dir "$DRIFT_RESULTS_DIR/panels" \
        ${PANEL_EXTRA_ARGS:-}
else
    python tools/render_drive_videos.py \
        --configs "$VIS_CONFIGS" \
        --reference cam4docc_gmo \
        --with-3d "${VIDEO_3D_CONFIGS:-cam4docc_gmo}" \
        --ann-file "$DRIFT_VAL_ANN_FILE" \
        --device cuda \
        --out-dir "$DRIFT_RESULTS_DIR/videos" \
        ${VIDEO_EXTRA_ARGS:-}
fi

echo "[vis] task $TASK done"
