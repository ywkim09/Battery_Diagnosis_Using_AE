#!/bin/bash -l

# Job
#SBATCH -A naiss2026-4-2317-gpu
#SBATCH -p gpu
#SBATCH -J ae_exp
#SBATCH --array=0            # the single experiment in EXPERIMENTS

# Resources
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gpus 1
#SBATCH -t 03:00:00
#SBATCH --mem=48G

# Output paths; create logs/ before submitting the job.
#SBATCH -o logs/slurm-%A_%a.out
#SBATCH -e logs/slurm-%A_%a.err

# Usage
#   mkdir -p logs && sbatch main.sh  run the configured experiment with SLURM
#   bash main.sh                    run on a GH200 GPU node (not the login node)
# Each run writes to "result/<timestamp> <name>"; labeled test metrics are in accuracy.csv and the
# unlabeled-data numbers are in "<run>/dataset-new/summary.csv".

# Create the log directory if it does not exist.
mkdir -p logs

# 1. Load the GH200 PyTorch module. Its Python cannot run on the EPYC login node.
if ! module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb; then
    echo "Failed to load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb." >&2
    exit 1
fi

# 2. Run from the submission directory using the venv created from this module.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"

PYTHON="$PWD/bat_ae/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Python environment not found at $PYTHON." >&2
    echo "Create bat_ae on a GH200 GPU node with the PyTorch module before submitting." >&2
    exit 1
fi
echo "Python: $PYTHON"
"$PYTHON" -c 'import sys; print("Python:", sys.executable)'
"$PYTHON" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())'
"$PYTHON" -c 'import matplotlib; print("matplotlib:", matplotlib.__version__)' || {
    echo "matplotlib is missing from $PYTHON. Install it in this environment before submitting." >&2
    exit 1
}

# 3. Run the experiments.
echo "Job started on $(hostname) at $(date)"

COMMON=(--pulse-detection --unlabel 1000 --cnn_kernel 10 --cnn-patience 5 --skip-new-data-pngs --time-threshold 0)
SNR_GATE=4.5    # training Normal SNR stays below this, training Gassing / Cracking above it (see log)

# "name|arguments"; the name becomes the result folder suffix.
# Baselines (same options, no pulse check): result/2026-11-04_23-02-33 *.
# --contrast runs: result/2026-11-05_11-49-10 * (dataset-test mean ~0.971, below the baselines' ~0.989).
# Since then, the leading zero padding of recordings is removed on load (39 files: Normal, 1 new Cracking).
# --pulse-ratio-quantile 0.99: a pulse whose std over the N samples after the onset / the pre-onset noise std
# is not above the 0.99 quantile of training Normal files gets the fixed N window instead of the AIC end.
# pcheck99 runs: result/2026-11-05_14-26-53 * (dataset-test mean ~0.991); with --contrast added:
# result/2026-11-05_15-26-09 * (~0.975), so --contrast is left out.
# "onsetfix" (2026-11-06): the onset is searched from sample --pre-guard + --pre-len (288) on, so every file has
# a noise reference for the pulse check, and AIC looks back only --aic-onset-window (500) samples from the
# envelope peak, so the window after the onset of a weak hit contains its peak.
# zerofix runs (no pulse check, current code): result/2026-11-06_15-38-10 *.
# Best so far: pcheck99 (result/2026-11-06_14-00-18 *): dataset-new chirp CNN 0.952, chirp RNN 0.894,
# spectrogram TabICL 0.924. The tests below add to that setting:
#   pca50:  XGBoost / TabICL get 50 principal components of the P90-masked features (fitted on the training split)
#   wiener: every model input is Wiener-filtered with the noise before the onset (gain floor 0.1 = -20 dB)
# 2026-11-11: 5 training classes (High, Medium added from Data/260928) and new data Data/261111_subset
# (was 3 classes and Data/261103_subset). Result folder names use "5" instead of "3".
# 2026-11-17: back to Data/261103_subset. Only the --classes clusters of Data/260928 are used for training,
# and only the matching subfolders of NEW_DATA (e.g. Normal / Gassing / Cracking) are classified.
# Figure folders are named after the predicted class (e.g. dataset-new/CNN/0_normal).
# 2026-11-24: five available classes from Data/Training: Cluster_0 (normal) ... Cluster_4 (EMI).
# The current run uses all five training classes; available active-learning samples are included.
# New data: "Data/261124_subset (261103)" and "Data/261124_subset_(261117)" (rough labels).
# Earlier 3-class runs (Data/261103_subset, Data/261117_subset), without --image-pca:
# result/2026-11-20_19-30-11 chirp 3 aic rnn pcheck99 pca50 N{500,1000} {1103,1117} (CNN 0.97-0.98).
# --image-pca 50 lowered the CNN (0.95-0.97): result/2026-11-20_19-3* ... imgpca50 ..., so it is left out.
CLASSES=(normal gassing cracking 220khz emi)
NEW_1103="Data/261103"
NEW_1117="Data/261117_subset"
NEW_1124_1103="Data/261124_subset (261103)"
NEW_1124_1117="Data/261124_subset_(261117)"
# "name|dataset key|active-learning setting". The "all" setting includes available active-learning data.
EXPERIMENTS=(
    "chirp_5_aic_rnn_pca50_N1000_261117_sw_gpu_active_learning_no_dataset_new_pngs_time0|1117|all"
)

run_experiment() {
    local name="${1%%|*}" rest="${1#*|}"
    local dataset="${rest%%|*}" setting="${rest#*|}" new_dir
    local options=(--method chirp --aic --rnn --classes "${CLASSES[@]}" --aic-onset-window 1500
        --pca 50 --N 1000 --sample-weight balanced)
    case "$dataset" in
        1103) new_dir="$NEW_1103" ;;
        1117) new_dir="$NEW_1117" ;;
        1124-1103) new_dir="$NEW_1124_1103" ;;
        1124-1117) new_dir="$NEW_1124_1117" ;;
        *) echo "Unknown dataset key '$dataset' in experiment '$name'" >&2; return 1 ;;
    esac
    case "$setting" in
        normal)
            options+=(--exclude-active-learning gassing --exclude-active-learning 220khz)
            ;;
        gassing)
            options+=(--exclude-active-learning normal --exclude-active-learning 220khz)
            ;;
        220khz)
            options+=(--exclude-active-learning normal --exclude-active-learning gassing)
            ;;
        all)
            ;;
        no_active)
            options+=(--exclude-active-learning normal
                --exclude-active-learning gassing
                --exclude-active-learning 220khz)
            ;;
        *) echo "Unknown active-learning setting '$setting' in experiment '$name'" >&2; return 1 ;;
    esac
    echo "=== Experiment: $name"
    printf '    %q' "$PYTHON" main.py "${COMMON[@]}" "${options[@]}" \
        --unlabeled-dir "$new_dir" --run-name "$name"
    printf '\n'
    "$PYTHON" main.py "${COMMON[@]}" "${options[@]}" --unlabeled-dir "$new_dir" --run-name "$name"
}

if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    # --array larger than EXPERIMENTS: the missing entry would run main.py with no options (fft)
    if [ "$SLURM_ARRAY_TASK_ID" -ge "${#EXPERIMENTS[@]}" ]; then
        echo "No experiment $SLURM_ARRAY_TASK_ID (only ${#EXPERIMENTS[@]} defined); nothing to run"
        exit 0
    fi
    run_experiment "${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}" || exit $?
else
    for experiment in "${EXPERIMENTS[@]}"; do
        run_experiment "$experiment" || exit $?
    done
fi

echo "Job completed at $(date)"
