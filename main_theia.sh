#!/bin/bash

# Usage
#   bash main_theia.sh            run the selected experiment
# Each run writes to "result/<timestamp> <name>"; labeled test metrics are in accuracy.csv and the
# unlabeled-data numbers are in "<run>/dataset-new/summary.csv".

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR" || exit 1

# Prefer a project-local environment; otherwise use the currently active Python.
if [ -z "${PYTHON:-}" ]; then
    for candidate in "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/bat_ae/bin/python" "$ROOT_DIR/mini_env/bin/python"; do
        if [ -x "$candidate" ]; then
            PYTHON="$candidate"
            break
        fi
    done
fi
PYTHON="${PYTHON:-$(command -v python3 || command -v python || true)}"
if [ -z "$PYTHON" ] || ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python was not found. Activate an environment or set PYTHON to its executable." >&2
    exit 1
fi

# JAX needs NVML to initialize CUDA. Use a user-local copy for the loaded driver if available.
if [ -r /sys/module/nvidia/version ]; then
    read -r nvidia_version < /sys/module/nvidia/version
    nvml_dir="$HOME/.local/opt/theia-nvml/$nvidia_version"
    if [ -r "$nvml_dir/libnvidia-ml.so.1" ]; then
        export LD_LIBRARY_PATH="$nvml_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

echo "Using Python: $PYTHON"
"$PYTHON" -c 'import sys; print("Python:", sys.executable)'
"$PYTHON" -c 'import matplotlib; print("matplotlib:", matplotlib.__version__)' || {
    echo "matplotlib is missing from $PYTHON. Install the project requirements in this environment." >&2
    exit 1
}

# Run the experiments.
echo "Experiments started on $(hostname) at $(date)"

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
# 2026-11-24: 5 classes from Data/Training: Cluster_0 (normal) ... Cluster_4 (EMI), label order below.
# The class names match the subfolders of the new data case-insensitively (Normal / Gassing / Cracking /
# 220kHz / EMI), which gives the dataset-new accuracy; other subfolders (261117_discussion) are skipped.
# New data: "Data/261124_subset (261103)" and "Data/261124_subset_(261117)" (rough labels).
# Earlier 3-class runs (Data/261103_subset, Data/261117_subset), without --image-pca:
# result/2026-11-20_19-30-11 chirp 3 aic rnn pcheck99 pca50 N{500,1000} {1103,1117} (CNN 0.97-0.98).
# --image-pca 50 lowered the CNN (0.95-0.97): result/2026-11-20_19-3* ... imgpca50 ..., so it is left out.
CLASSES=(normal gassing cracking 220khz emi)
NEW_1103="Data/261103"
NEW_1117="Data/261117_subset"
NEW_1124_1103="Data/261124_subset (261103)"
NEW_1124_1117="Data/261124_subset_(261117)"
# "name|dataset key|active-learning setting". Centralized Data/Training/active_learning samples are
# merged by their Cluster_n folder into training, except for the excluded classes in each setting.
# The two dataset keys are tested separately.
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

if [ "$#" -gt 1 ]; then
    echo "Usage: bash main.sh [experiment-index|all]" >&2
    exit 2
fi

selection="${1:-all}"
if [ "$selection" = "all" ]; then
    for experiment in "${EXPERIMENTS[@]}"; do
        run_experiment "$experiment" || exit $?
    done
else
    if [[ ! "$selection" =~ ^[0-9]+$ ]]; then
        echo "Invalid experiment '$selection'. Use an index from 0 to $((${#EXPERIMENTS[@]} - 1)), or 'all'." >&2
        exit 2
    fi
    index=$((10#$selection))
    if [ "$index" -ge "${#EXPERIMENTS[@]}" ]; then
        echo "No experiment $index (only ${#EXPERIMENTS[@]} defined)" >&2
        exit 2
    fi
    run_experiment "${EXPERIMENTS[$index]}" || exit $?
fi

echo "Experiments completed at $(date)"
