"""Script version of data_analysis_fourier.ipynb.

Trains AR / XGBoost / TabPFN / TabICL classifiers (plus a CNN: 1D on the FFT
spectrum, 2D on the wavelet / mel / spectrogram / chirp time-frequency image, and with --rnn a GRU on the
same time-frequency image from the pulse onset to its AIC-detected end) on labeled AE signals
(the clusters chosen with --classes; any cluster left out is classified by the
trained models afterwards), and then applies the trained models to an
unlabeled test folder.

Figures that the notebook displayed inline are saved to result/figures/.
"""
import os, datetime
os.environ["TABPFN_TOKEN"] = "tabpfn_sk_XunEHXfPuSuIUN-eZ-CyxZIT-AEXiWb28Zqu2xaJM3c"
import copy
import time
from pathlib import Path
import pickle
import matplotlib
import shap
import argparse

matplotlib.use("Agg")

import matplotlib.patches as mpatches  
import math
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
import pywt
from scipy.signal import hilbert
from matplotlib.colors import ListedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import entropy
import torch
from torch import nn
from show_selected_pngs import create_gallery

TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if TORCH_DEVICE.type == "cuda":
    print(f"PyTorch device: {TORCH_DEVICE} ({torch.cuda.get_device_name(TORCH_DEVICE)})")
else:
    print("PyTorch device: cpu")

print("Loading modules")
parser = argparse.ArgumentParser(description="AE signal change detection")
parser.add_argument("--time-threshold", type=float, default=0.00005)
parser.add_argument("--N", type=int, default=1000)
parser.add_argument("--method", choices=["fft", "wavelet", "mel", "spectrogram", "chirp"], default="fft",
                    help="spectrogram: STFT power in dB on the linear FFT bins (the mel STFT without the "
                         "mel filterbank; same --mel-n-fft / --mel-win-length / --mel-hop-length)")
parser.add_argument("--pulse-detection", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--aic", action=argparse.BooleanOptionalAction, default=False)

parser.add_argument("--aic-window", type=int, default=1500,
                    help="--rnn: the pulse end is the AIC change point of the envelope in [peak, peak + this] "
                         "(samples); without --aic the onset is the fixed --time-threshold sample and the end "
                         "is searched in [onset, onset + this]")
parser.add_argument("--aic-onset-window", type=int, default=500,
                    help="--aic: the onset is the AIC change point of the envelope in [peak - this, peak] "
                         "(samples). Training hits rise within ~330 samples; a longer window lets AIC pick a "
                         "noise wobble far before a weak hit, so the window after the onset misses the peak "
                         "(was --aic-window, 1500, before 2026-11-06)")
parser.add_argument("--pulse-min-us", type=float, default=3,
                    help="--rnn: shortest pulse (onset to end, us); a shorter AIC end is moved to onset + this")
parser.add_argument("--unlabel", type=int, default=None,
                    help="Use only this many randomly chosen unlabeled CSV files (default: all)")
parser.add_argument("--image-pca", type=int, default=0,
                    help="CNN / RNN: replace each input image by its reconstruction from this many principal "
                         "components fitted on the training split (0: off). CNN: PCA over whole images (dB); "
                         "RNN: pulse images have different lengths, so PCA over the frequency bins of each time "
                         "step (dB). Applied inside the models, so test and new data get the same projection")
parser.add_argument("--spec-augment", action="store_true",
                    help="SpecAugment (Park et al., 2019; masking only, no time warping) on the CNN / RNN training "
                         "batches: random frequency bands and time spans of each image are set to the training mean")
parser.add_argument("--specaug-freq-masks", type=int, default=2, help="--spec-augment: frequency masks per image")
parser.add_argument("--specaug-freq-width", type=float, default=0.15,
                    help="--spec-augment: widest frequency mask, as a fraction of the frequency bins")
parser.add_argument("--specaug-time-masks", type=int, default=2, help="--spec-augment: time masks per image")
parser.add_argument("--specaug-time-width", type=float, default=0.1,
                    help="--spec-augment: widest time mask, as a fraction of the image (RNN: of the pulse) length")
parser.add_argument("--sample-weight", choices=["none", "balanced"], default="none",
                    help="balanced: weight each training (and validation) sample by n / (n_classes * n_in_its_class) "
                         "in XGBoost (sample_weight) and the CNN / RNN loss; ARMA, TabPFN and TabICL are unchanged")
parser.add_argument("--unlabeled-dir", default="Data/261111_subset",
                    help="Folder of the unlabeled (new) data, searched recursively for CSV files "
                         "(was Data/261103_subset before 2026-11-11)")
parser.add_argument("--classes", "--class", "-class", dest="classes", nargs="+",
                    default=["normal", "gassing", "cracking"],
                    help="Training classes in label order, e.g. --classes normal gassing cracking "
                         "(also accepts \"['normal', 'gassing', 'cracking']\")")
parser.add_argument("--exclude-active-learning", action="append", default=[],
                    help="Exclude active-learning samples for a training class (may be repeated)")

parser.add_argument("--mel-n-mels", type=int, default=40)
parser.add_argument("--mel-n-fft", type=int, default=256)
parser.add_argument("--spectrogram-f-max", type=float, default=None,
                    help="--method spectrogram: keep only the FFT bins up to this frequency (kHz) for training "
                         "and testing, e.g. 2000 (default: all bins up to Nyquist, 5000 kHz at 10 MHz)")
parser.add_argument("--mel-win-length", type=int, default=128)
parser.add_argument("--mel-hop-length", type=int, default=8)

parser.add_argument("--transform-full-signal", action=argparse.BooleanOptionalAction, default=True,
                    help="wavelet / mel / chirp: transform the whole recording, then keep the onset window "
                         "(no edge effects at the window borders). fft always uses the window only")

# --method chirp: instantaneous-frequency (IF) posterior of the chirpgp model (Zhao et al., 2023)
parser.add_argument("--chirp-n-freqs", type=int, default=128, help="Frequency bins of the chirp IF image")
parser.add_argument("--chirp-f-max", type=float, default=2000.0, help="Top of the chirp IF image (kHz)")
parser.add_argument("--chirp-mle-files", type=int, default=64,
                    help="Labeled training windows used to fit the chirp model parameters by MLE "
                         "(0: keep the --chirp-params / --chirp-xi values)")
parser.add_argument("--chirp-params", type=float, nargs=6, default=[0.1, 0.45, 0.1, 5.0, 1.0, 200.0],
                    metavar=("LAM", "B", "DELTA", "ELL", "SIGMA", "F0"),
                    help="Chirp model parameters (MLE starting point): damping (1/us), chirp dispersion, "
                         "initial chirp variance, IF length scale (us), IF magnitude, initial IF (kHz)")
parser.add_argument("--chirp-xi", type=float, default=0.01,
                    help="Measurement noise variance of the chirp model (window scaled to max |amplitude| 1); "
                         "not fitted. With --chirp-xi-auto only the fallback for files without a noise reference")
parser.add_argument("--chirp-xi-auto", action=argparse.BooleanOptionalAction, default=False,
                    help="Chirp: estimate Xi per file from the waveform before the pulse instead of the fixed "
                         "--chirp-xi: variance of the noise reference [onset - --pre-guard - --pre-len, "
                         "onset - --pre-guard) divided by the squared scale of the smoothed signal, clipped to "
                         "[--chirp-xi-min, 1]. Weak hits and noise files get a larger Xi (more smoothing), "
                         "strong hits a smaller one. Also used by the MLE of the chirp parameters")
parser.add_argument("--chirp-xi-min", type=float, default=1e-4,
                    help="--chirp-xi-auto: smallest Xi, so a very clean reference cannot make the filter trust "
                         "every sample")

parser.add_argument("--cnn-epochs", type=int, default=100)
parser.add_argument("--cnn-patience", type=int, default=15)
parser.add_argument("--cnn-batch-size", type=int, default=32)
parser.add_argument("--cnn-lr", type=float, default=1e-3)
parser.add_argument("--min-max-scale", "--min_max_scale", dest="min_max_scale", action="store_true",
                    help="Scale each CNN input spectrum / spectrogram to [0, 1] by its own min and max "
                         "(instead of standardizing with the training-set mean / std)")
parser.add_argument("--cnn-kernel", "--cnn_kernel", dest="cnn_kernel", type=int, default=3,
                    help="Conv kernel size; 1D: k, 2D: k x k")
parser.add_argument("--plot-full-image", action=argparse.BooleanOptionalAction, default=True,
                    help="dataset-test / dataset-new / held-out figures: draw the wavelet / mel / chirp image of "
                         "the whole recording with the model input boxed, instead of the input window only")
parser.add_argument("--skip-new-data-pngs", action="store_true",
                    help="Skip PNG plots under dataset-new; keep summaries and save only ambiguous CNN figures "
                         "under the run directory")
parser.add_argument("--rnn", action=argparse.BooleanOptionalAction, default=False,
                    help="Train a GRU on the --method image (wavelet / mel / spectrogram / chirp; wavelet for fft) "
                         "from the onset to the AIC pulse end")
parser.add_argument("--rnn-time-pool", type=int, default=10,
                    help="Average the wavelet / chirp pulse image over this many samples per RNN time step "
                         "(mel / spectrogram keep one step per --mel-hop-length)")
parser.add_argument("--rnn-hidden", type=int, default=64)
parser.add_argument("--rnn-layers", type=int, default=2)
parser.add_argument("--rnn-epochs", type=int, default=100)
parser.add_argument("--rnn-patience", type=int, default=15)
parser.add_argument("--rnn-batch-size", type=int, default=32)
parser.add_argument("--rnn-lr", type=float, default=1e-3)
parser.add_argument("--tabpfn", action=argparse.BooleanOptionalAction, default=True,
                    help="Train a TabPFN classifier on the feature vectors")
parser.add_argument("--tabicl", action=argparse.BooleanOptionalAction, default=True,
                    help="Train a TabICL classifier on the feature vectors")
parser.add_argument("--tab-max-features", type=int, default=500,
                    help="TabPFN / TabICL: feature vectors longer than this are reduced by PCA "
                         "(fitted on the training set) to this many components; 0 disables PCA")
parser.add_argument("--tab-device", default="auto",
                    help="TabPFN / TabICL device: auto, cpu or cuda")
parser.add_argument("--run-name", default="",
                    help="Appended to the result folder name, e.g. 'wavelet 3 min_max aic'")
parser.add_argument("--snr-gate", type=float, default=None,
                    help="Unlabeled data: a hit whose onset-window peak / pre-trigger noise std is at least "
                         "this value cannot be predicted Normal (default: off)")
parser.add_argument("--reject-quantile", type=float, default=None,
                    help="Unlabeled data: open-set rejection. A hit whose spectral shape is farther from its "
                         "predicted class than this quantile of the training within-class kNN distances "
                         "becomes 'Unknown' (e.g. 0.95; default: off)")
parser.add_argument("--reject-k", type=int, default=5, help="k of the kNN distance used by --reject-quantile")
parser.add_argument("--contrast", action=argparse.BooleanOptionalAction, default=False,
                    help="Model inputs (feature vectors, CNN, RNN) become the pulse in dB minus the noise just "
                         "before it: per frequency, the median over time of the --method transform of samples "
                         "[onset - --pre-guard - --pre-len, onset - --pre-guard), transformed on their own. "
                         "Files without that much pre-onset signal are dropped. Figures keep the raw transform")
parser.add_argument("--pulse-ratio-quantile", type=float, default=None,
                    help="--rnn: a pulse counts as significant if the std of the N samples after its onset / the "
                         "std of the noise reference before it (--pre-len / --pre-guard) exceeds this quantile of "
                         "that ratio over the training-split Normal files (e.g. 0.99). Otherwise the AIC end is "
                         "not used and the RNN gets the fixed N-sample window (default: always use the AIC end). "
                         "With this or --contrast, the onset is searched only from sample --pre-guard + --pre-len "
                         "on, so every file has a full noise reference")
parser.add_argument("--pre-len", type=int, default=256,
                    help="--contrast / --pulse-ratio-quantile: noise reference length (samples)")
parser.add_argument("--pre-guard", type=int, default=32,
                    help="--contrast / --pulse-ratio-quantile: gap between the noise reference and the onset "
                         "(samples), so a slightly "
                         "late AIC onset does not put the pulse start into the noise")
parser.add_argument("--wiener", action=argparse.BooleanOptionalAction, default=False,
                    help="Wiener-filter the --method transform before every model (feature vectors, CNN, RNN): "
                         "per frequency, the noise power N is the median over time of the transform of the "
                         "noise reference [onset - --pre-guard - --pre-len, onset - --pre-guard); each "
                         "time-frequency value of power P is multiplied by max(1 - N / P, --wiener-floor). "
                         "Bins at the noise level are suppressed, bins well above it keep their level. "
                         "Figures keep the raw transform")
parser.add_argument("--wiener-floor", type=float, default=0.1,
                    help="--wiener: smallest gain (amplitude), so suppressed bins stay finite in dB "
                         "(0.1 = -20 dB)")
parser.add_argument("--pca", type=float, default=0,
                    help="XGBoost / TabPFN / TabICL: after the P90 feature mask, standardize the feature vectors "
                         "and project them on principal components fitted on the training split. >= 1: number "
                         "of components; in (0, 1): smallest number explaining this fraction of the variance; "
                         "0: off. CNN and RNN are not affected; SHAP is skipped (components have no "
                         "time-frequency position)")
args = parser.parse_args()

time_threshold = args.time_threshold
N = args.N
method = args.method
PULSE_DETECTION_BOOL = args.pulse_detection
AIC_BOOL = args.aic

MEL_N_MELS = args.mel_n_mels
MEL_N_FFT = args.mel_n_fft
MEL_WIN_LENGTH = args.mel_win_length
MEL_HOP_LENGTH = args.mel_hop_length
FULL_SIGNAL = args.transform_full_signal

if args.cnn_kernel < 1:
    parser.error("--cnn-kernel must be a positive integer")
if args.rnn and not args.pulse_detection:
    parser.error("--rnn needs --pulse-detection (the pulse starts at the detected onset)")
if args.aic_window < 3:
    parser.error("--aic-window must be at least 3")
if args.aic_onset_window < 3:
    parser.error("--aic-onset-window must be at least 3")
if args.pulse_min_us < 0:
    parser.error("--pulse-min-us must be non-negative")

FIGURE_DIR = os.path.join('result', " ".join(filter(None, [
    datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'), args.run_name])))

cluster_folders = {
    "normal": Path("Data/Training/Cluster_0 (normal)"),
    "gassing": Path("Data/Training/Cluster_1 (gassing)"),
    "cracking": Path("Data/Training/Cluster_2 (cracking)"),
    # Class names match the new-data subfolder names case-insensitively (220kHz/, EMI/), which gives their labels
    "220khz": Path("Data/Training/Cluster_3 (220kHz)"),
    "emi": Path("Data/Training/Cluster_4 (EMI)"),
}
# Display names (figure titles, accuracy.csv columns); others are capitalized, e.g. "Normal"
CLASS_DISPLAY_NAMES = {"220khz": "220kHz", "emi": "EMI"}

unlabeled_folders = {
    "test": Path(args.unlabeled_dir),
}

AR_ORDER = 100
# Training classes, in label order (0, 1, 2, ...). Accept both "normal gassing" and
# "['normal', 'gassing']" (or the shell-split pieces of it).
TRAIN_CLASSES = []
for token in args.classes:
    for name in token.replace("[", " ").replace("]", " ").replace(",", " ").split():
        name = name.strip("'\"").lower()
        if name and name not in TRAIN_CLASSES:
            TRAIN_CLASSES.append(name)
unknown_classes = [c for c in TRAIN_CLASSES if c not in cluster_folders]
if unknown_classes:
    parser.error(f"unknown class(es) {unknown_classes}; choose from {list(cluster_folders)}")
if len(TRAIN_CLASSES) < 2:
    parser.error("--classes needs at least two classes")
ACTIVE_LEARNING_ROOT = Path("Data/Training/active_learning")
ACTIVE_LEARNING_FOLDERS = {
    class_name: ACTIVE_LEARNING_ROOT / cluster_folders[class_name].name
    for class_name in TRAIN_CLASSES
}
ACTIVE_LEARNING_USED_FILES = {class_name: [] for class_name in TRAIN_CLASSES}
EXCLUDED_ACTIVE_LEARNING_CLASSES = set()
for class_name in args.exclude_active_learning:
    class_name = class_name.lower()
    if class_name not in cluster_folders:
        parser.error(f"unknown --exclude-active-learning class {class_name!r}; choose from {list(cluster_folders)}")
    if class_name not in TRAIN_CLASSES:
        parser.error(f"--exclude-active-learning class {class_name!r} is not in --classes")
    if not ACTIVE_LEARNING_FOLDERS[class_name].is_dir():
        parser.error(f"no active-learning folder exists for class {class_name!r}")
    EXCLUDED_ACTIVE_LEARNING_CLASSES.add(class_name)
# Labeled clusters not used for training; classified by the trained models afterwards
# Only the --classes clusters are loaded (e.g. 3 classes: normal, gassing, cracking); the others are not used.
# (Before 2026-11-17 the left-out clusters were loaded and classified as held-out clusters.)
HELD_OUT_CLASSES = []
def display_name(key):
    """Display name of a class key: "220khz" -> "220kHz", "emi" -> "EMI", "normal" -> "Normal"."""
    return CLASS_DISPLAY_NAMES.get(key, key.capitalize())


AR_CLASS_NAMES = [display_name(c) for c in TRAIN_CLASSES]
# Unlabeled predictions get one extra class id, len(AR_CLASS_NAMES), when open-set rejection is on
UNKNOWN_ID = len(AR_CLASS_NAMES)
OUTPUT_CLASS_NAMES = AR_CLASS_NAMES + (["Unknown"] if args.reject_quantile is not None else [])
CLASS_COLORS = {"normal": "blue", "gassing": "green", "cracking": "red", "mixed": "purple",
                "220khz": "orange", "emi": "gold", "unknown": "gray"}
# Classifiers on the (masked) feature vector
MODEL_LST = ["XGBoost"] + (["TabPFN"] if args.tabpfn else []) + (["TabICL"] if args.tabicl else [])
# Feature-vector classifiers that also get SHAP analysis
SHAP_MODEL_LST = ["XGBoost"]
# Methods that produce a time-frequency image (2D CNN input); fft gives a 1D spectrum.
IMAGE_METHODS = ("wavelet", "mel", "spectrogram", "chirp")
IMAGE_TITLES = {"wavelet": "Wavelet scalogram", "mel": "Mel spectrogram",
                "spectrogram": "Spectrogram", "chirp": "Chirp IF posterior"}
# STFT images (Hann frames every --mel-hop-length samples, power in dB)
STFT_METHODS = ("mel", "spectrogram")
# Images on a linear magnitude scale starting at 0; mel / spectrogram are in dB
LINEAR_IMAGE_METHODS = ("wavelet", "chirp")
# Image of the RNN's onset-to-end pulse input: that of --method (fft has no time axis, so wavelet)
RNN_METHOD = method if method in IMAGE_METHODS else "wavelet"

if args.pulse_ratio_quantile is not None:
    if not args.rnn:
        parser.error("--pulse-ratio-quantile only affects the RNN pulse; add --rnn")
    if not 0 < args.pulse_ratio_quantile < 1:
        parser.error("--pulse-ratio-quantile must be in (0, 1)")
    if "normal" not in TRAIN_CLASSES:
        parser.error("--pulse-ratio-quantile needs 'normal' among --classes (its threshold comes from Normal)")
if args.contrast and args.wiener:
    parser.error("--contrast and --wiener both rewrite the model inputs from the noise reference; use one")
if args.wiener and not 0 < args.wiener_floor <= 1:
    parser.error("--wiener-floor must be in (0, 1]")
if args.pca < 0:
    parser.error("--pca must be 0 (off), a fraction in (0, 1) or a number of components >= 1")
# The model inputs are rewritten from the noise reference before the onset
NOISE_REFERENCE_INPUTS = args.contrast or args.wiener
if NOISE_REFERENCE_INPUTS:
    if not args.pulse_detection:
        parser.error("--contrast / --wiener need --pulse-detection (the noise reference ends at the detected onset)")
    if args.pre_len < 2 or args.pre_guard < 0:
        parser.error("--pre-len must be at least 2 and --pre-guard non-negative")
    if (method in STFT_METHODS or (args.rnn and RNN_METHOD in STFT_METHODS)) and args.pre_len < MEL_WIN_LENGTH:
        parser.error(f"--pre-len must be at least --mel-win-length ({MEL_WIN_LENGTH}) for mel / spectrogram")
if args.pulse_ratio_quantile is not None and (args.pre_len < 2 or args.pre_guard < 0):
    parser.error("--pre-len must be at least 2 and --pre-guard non-negative")
# --chirp-xi-auto: Xi of each chirp-smoothed signal comes from the noise reference before its onset
CHIRP_XI_AUTO = args.chirp_xi_auto and method == 'chirp'
if CHIRP_XI_AUTO:
    if not args.pulse_detection:
        parser.error("--chirp-xi-auto needs --pulse-detection (the noise reference ends at the detected onset)")
    if args.pre_len < 32 or args.pre_guard < 0:
        parser.error("--chirp-xi-auto needs --pre-len >= 32 and a non-negative --pre-guard")
    if not 0 < args.chirp_xi_min < 1:
        parser.error("--chirp-xi-min must be in (0, 1)")

# With --contrast or --pulse-ratio-quantile, the onset is searched only from this sample on, so every
# pulse keeps a full noise reference [onset - --pre-guard - --pre-len, onset - --pre-guard) before it.
# Otherwise a noise-only recording can anchor at its first samples: no noise reference, so --contrast
# drops the file and the pulse check cannot judge it (it kept a few-us AIC end).
ONSET_SKIP = (args.pre_guard + args.pre_len
              if args.pulse_detection and (NOISE_REFERENCE_INPUTS or CHIRP_XI_AUTO
                                           or args.pulse_ratio_quantile is not None) else 0)


_START_TIME = time.time()


def log(msg):
    print(f"[{time.time() - _START_TIME:8.1f}s] {msg}", flush=True)


# Dotted horizontal lines on every time-frequency image (kHz): gassing sits below 100 kHz,
# cracking around 500 kHz
BAND_LINES_KHZ = (100, 500)


def mark_band_lines(ax, color="white"):
    """Dotted lines at BAND_LINES_KHZ on a time-frequency image whose y axis is in kHz."""
    for f_khz in BAND_LINES_KHZ:
        ax.axhline(f_khz, color=color, linestyle=":", linewidth=0.8)


def save_current_figure(name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIGURE_DIR, name) , dpi=150)
    plt.close()

def onset_anchor_index(signal, time_values=None, skip=None):
    """Envelope peak (--aic) or first sample at or after time_threshold, never before sample skip
    (default ONSET_SKIP)."""
    skip = ONSET_SKIP if skip is None else skip
    signal = np.asarray(signal, dtype=float)
    if AIC_BOOL:
        # The anchor is the envelope peak (the pulse) at or after time_threshold; the onset is
        # searched backwards from it. A level crossing ("envelope >= x% of max") would fire on
        # noise when the pulse is barely above the noise floor. Only peaks with N samples after
        # them count, so that a noise-only recording does not anchor at its last samples.
        envelope = np.abs(hilbert(signal))
        if float(np.max(envelope)) == 0:
            raise ValueError("Signal envelope is zero; onset cannot be detected.")
        time_values = np.asarray(time_values, dtype=float)
        candidates = np.flatnonzero(time_values >= time_threshold)
        candidates = candidates[(candidates >= skip) & (candidates <= len(signal) - N)]
        if len(candidates) == 0:
            raise ValueError(f"No sample at or after {time_threshold} s and sample {skip} "
                             f"with {N} samples after it.")
        return int(candidates[np.argmax(envelope[candidates])])
    else:
        # Without AIC the anchor is simply the first sample at or after time_threshold
        if time_values is None:
            raise ValueError(
                "Time values are required when AIC is disabled."
            )
        time_values = np.asarray(time_values, dtype=float)
        if len(time_values) != len(signal):
            raise ValueError("Signal and time values must have the same length.")
        above = np.flatnonzero(time_values >= time_threshold)
        above = above[above >= skip]

    if len(above) == 0:
        raise ValueError(f"No sample at or after {time_threshold} s and sample {skip}.")
    return int(above[0])


def onset_picker(signal, time_values=None, skip=None):
    """Pulse onset: AIC change point of the envelope in [peak - --aic-onset-window, peak], searched
    again in [skip, peak] if that onset lies before sample skip (default ONSET_SKIP)."""
    skip = ONSET_SKIP if skip is None else skip
    signal = np.asarray(signal, dtype=float)
    peak = onset_anchor_index(signal, time_values, skip)
    if not AIC_BOOL:
        return peak
    envelope = np.abs(hilbert(signal))
    lower = max(peak - args.aic_onset_window, 0)
    onset = lower + aic_change_point(envelope[lower:peak + 1]) if peak - lower >= 3 else peak
    if onset < skip:
        # Only then search again in [skip, peak]: an onset already at or after skip stays unchanged
        lower = skip
        onset = lower + aic_change_point(envelope[lower:peak + 1]) if peak - lower >= 3 else peak
    # The N-sample segment after the onset must fit in the recording
    return min(onset, len(signal) - N)


def aic_change_point(window):
    """Index in window that splits it into two parts of most different variance (minimum AIC)."""
    split_indices = np.arange(2, len(window) - 1)
    cumulative_sum = np.cumsum(window)
    cumulative_square_sum = np.cumsum(window**2)
    left_count = split_indices
    right_count = len(window) - split_indices
    left_sum = cumulative_sum[split_indices - 1]
    right_sum = cumulative_sum[-1] - left_sum
    left_square_sum = cumulative_square_sum[split_indices - 1]
    right_square_sum = cumulative_square_sum[-1] - left_square_sum
    left_ssr = np.maximum(
        left_square_sum - left_sum**2 / left_count,
        np.finfo(float).eps,
    )
    right_ssr = np.maximum(
        right_square_sum - right_sum**2 / right_count,
        np.finfo(float).eps,
    )
    aic_scores = (
        left_count * np.log(left_ssr / left_count)
        + right_count * np.log(right_ssr / right_count)
        + 8
    )
    return int(split_indices[np.argmin(aic_scores)])


def pulse_end_picker(signal, onset, time_values):
    """Pulse end (exclusive): AIC change point of the envelope in [peak, peak + --aic-window].
    peak is the onset anchor (envelope peak) with --aic, else the onset itself (fixed time_threshold).
    The pulse lasts at least --pulse-min-us (up to the last recorded sample)."""
    signal = np.asarray(signal, dtype=float)
    # Recordings are zero-padded after the acquisition window; AIC would pick the step to exact zeros
    nonzero = np.flatnonzero(signal != 0)
    stop = int(nonzero[-1]) + 1 if len(nonzero) else len(signal)
    envelope = np.abs(hilbert(signal[:stop]))
    peak = onset_anchor_index(signal, time_values) if AIC_BOOL else onset
    upper = min(peak + args.aic_window, stop)
    if upper - peak < 4:
        raise ValueError(f"only {upper - peak} recorded samples after the envelope peak")
    end = peak + aic_change_point(envelope[peak:upper])
    dt_us = (time_values[1] - time_values[0]) * 1e6
    min_samples = int(np.ceil(args.pulse_min_us / dt_us - 1e-9))
    return min(max(end, onset + min_samples), stop)


def onset_segment(dataframe, N, context):
    try:
        onset = onset_picker(
            dataframe["Amplitude (V)"].to_numpy(),
            dataframe["Time (s)"].to_numpy(),
        )
    except ValueError as error:
        log(f"  Skipping {context}: {error}")
        return None
    if ONSET_SKIP:
        # Report the files whose onset the ONSET_SKIP limit moved
        try:
            unrestricted = onset_picker(dataframe["Amplitude (V)"].to_numpy(),
                                        dataframe["Time (s)"].to_numpy(), skip=0)
        except ValueError:
            unrestricted = None
        if unrestricted != onset:
            log(f"  {context}: onset at sample {unrestricted} moved to {onset} (search starts at sample "
                f"{ONSET_SKIP} = --pre-guard + --pre-len, to keep a noise reference before the onset)")

    segment = dataframe.iloc[onset:onset + N].copy()
    if len(segment) < N:
        log(
            f"  Skipping {context}: only {len(segment)} samples remain after "
            f"onset; {N} required."
        )
        return None
    return segment


def first_segment_after_threshold(dataframe, N, time_threshold, context):
    signal = dataframe.loc[dataframe["Time (s)"] >= time_threshold]
    if len(signal) < N:
        log(
            f"  Skipping {context}: only {len(signal)} samples remain after "
            f"time threshold; {N} required."
        )
        return None
    return signal.iloc[:N].copy()


# ---------------------------------------------------------------------------
# Data loading / segmentation
# ---------------------------------------------------------------------------
# Sample interval (us) of the loaded recordings, set by load_clusters (0.1 us at 10 MHz)
SAMPLE_INTERVAL_US = 0.1


def load_clusters(folders, max_files=None, subfolders=None, active_learning_folders=None,
                  exclude_active_learning=None):
    """max_files: load a random subset (fixed seed) of at most this many CSV files per folder.
    subfolders: keep only the files whose first subfolder name is in this list (case-insensitive).
    active_learning_folders: class -> centralized active-learning folder, merged into that class.
    exclude_active_learning: classes whose centralized active-learning files are omitted."""
    clusters = {}
    for cluster, folder in folders.items():
        csv_files = [
            (csv_file, csv_file.relative_to(folder))
            for csv_file in sorted(folder.rglob("*.csv"))
        ]
        active_folder = (active_learning_folders or {}).get(cluster)
        if active_folder is not None and active_folder.is_dir():
            active_files = sorted(active_folder.rglob("*.csv"))
            if cluster in (exclude_active_learning or set()):
                ACTIVE_LEARNING_USED_FILES[cluster] = []
                log(f"  '{cluster}': excluding {len(active_files)} active-learning CSV files")
            else:
                ACTIVE_LEARNING_USED_FILES[cluster] = [
                    (active_folder / csv_file.relative_to(active_folder)).as_posix()
                    for csv_file in active_files
                ]
                csv_files.extend(
                    (csv_file, Path("active_learning") / csv_file.relative_to(active_folder))
                    for csv_file in active_files
                )
                log(f"  '{cluster}': including {len(active_files)} active-learning CSV files")
        csv_files.sort(key=lambda entry: entry[1].as_posix())
        if subfolders is not None:
            wanted = {name.lower() for name in subfolders}
            n_all = len(csv_files)
            csv_files = [entry for entry in csv_files
                         if len(entry[1].parts) > 1 and entry[1].parts[0].lower() in wanted]
            log(f"  '{cluster}': {len(csv_files)} of {n_all} CSV files in the subfolders {sorted(wanted)}")
        if max_files is not None and max_files < len(csv_files):
            rng = np.random.default_rng(42)
            chosen = rng.choice(len(csv_files), size=max_files, replace=False)
            log(f"  Using {max_files} of {len(csv_files)} CSV files in '{cluster}' (random, seed 42)")
            csv_files = [csv_files[i] for i in sorted(chosen)]
        log(f"  Loading '{cluster}': {len(csv_files)} CSV files from {folder}")
        clusters[cluster] = {
            relative_path.with_suffix("").as_posix(): read_csv_file(csv_file)
            for csv_file, relative_path in csv_files
        }
        if clusters[cluster]:
            global SAMPLE_INTERVAL_US
            t = next(iter(clusters[cluster].values()))["Time (s)"].to_numpy()
            SAMPLE_INTERVAL_US = float(t[1] - t[0]) * 1e6
        stripped = [df.attrs["leading_zeros"] for df in clusters[cluster].values() if df.attrs.get("leading_zeros")]
        if stripped:
            log(f"  '{cluster}': removed the leading zero padding of {len(stripped)} files "
                f"({int(np.median(stripped))} samples median, {max(stripped)} max)")
    return clusters


# A recording that starts with at least this many exact zeros was zero-padded before the acquisition
# started; a few zeros are ordinary quantized samples
LEADING_ZERO_PADDING = 32


def read_csv_file(csv_file):
    """Recording as a DataFrame (Time (s), Amplitude (V)), without the leading zero padding: otherwise
    the AIC onset lands on the step from zeros to signal and the noise before it is mostly zeros.
    The number of removed samples is in df.attrs["leading_zeros"]."""
    if csv_file.name.startswith("raw"):
        df = pd.read_csv(csv_file)
    else:
        df = pd.read_csv(csv_file, skiprows=11, header=None, names=['Time (s)', 'Amplitude (V)'])
    nonzero = np.flatnonzero(df['Amplitude (V)'].to_numpy() != 0)
    first = int(nonzero[0]) if len(nonzero) else 0
    if first >= LEADING_ZERO_PADDING:
        df = df.iloc[first:].reset_index(drop=True)
        df.attrs["leading_zeros"] = first
    return df


def save_active_learning_manifest():
    lines = [
        "# Active-learning data used",
        "",
        f"Run: `{os.path.basename(FIGURE_DIR)}`",
        "",
    ]
    for class_name in TRAIN_CLASSES:
        label = display_name(class_name)
        if class_name in EXCLUDED_ACTIVE_LEARNING_CLASSES:
            lines.append(f"## {label}")
            lines.extend(["", "Excluded by `--exclude-active-learning`.", ""])
            continue
        files = ACTIVE_LEARNING_USED_FILES[class_name]
        lines.append(f"## {label} ({len(files)} CSV files)")
        lines.append("")
        if files:
            lines.extend(f"- `{file_path}`" for file_path in files)
        else:
            lines.append("No active-learning CSV files were included.")
        lines.append("")

    os.makedirs(FIGURE_DIR, exist_ok=True)
    manifest_path = os.path.join(FIGURE_DIR, "active_learning_data.md")
    with open(manifest_path, "w", encoding="utf-8") as manifest:
        manifest.write("\n".join(lines))
    log(f"Saved active-learning manifest: {manifest_path}")


def process_data(cluster_data, N, time_threshold):
    signal_data = {} if PULSE_DETECTION_BOOL else {"normal": {}}

    for cluster_name, file_data in cluster_data.items():
        signal_data[cluster_name] = {}
        for file_name, dataframe in file_data.items():
            noise_mask = dataframe["Time (s)"] < time_threshold
            if PULSE_DETECTION_BOOL:
                segment = onset_segment(
                    dataframe,
                    N,
                    f"{cluster_name}/{file_name}",
                )
                # If onset detection fails for a normal file (e.g. AIC envelope),
                # keep it by taking the first N samples after time_threshold.
                if segment is None and cluster_name == "normal":
                    log(f"  Falling back to first {N} samples after time threshold")
                    segment = first_segment_after_threshold(
                        dataframe,
                        N,
                        time_threshold,
                        f"{cluster_name}/{file_name}",
                    )
                if segment is not None:
                    signal_data[cluster_name][file_name] = [segment]
            else:
                signal_data["normal"][file_name] = [
                    dataframe.loc[noise_mask].copy()
                ]
                segment = first_segment_after_threshold(
                    dataframe,
                    N,
                    time_threshold,
                    f"{cluster_name}/{file_name}",
                )
                if segment is not None:
                    signal_data[cluster_name][file_name] = [segment]
    return signal_data


def process_unlabeled_data(cluster_data, N):
    signal_data = {}

    for cluster_name, file_data in cluster_data.items():
        signal_data[cluster_name] = {}
        for file_name, dataframe in file_data.items():
            if PULSE_DETECTION_BOOL:
                segment = onset_segment(
                    dataframe,
                    N,
                    f"{cluster_name}/{file_name}",
                )
                if segment is not None:
                    signal_data[cluster_name][file_name] = [segment]
            else:
                segment = first_segment_after_threshold(
                    dataframe,
                    N,
                    time_threshold,
                    f"{cluster_name}/{file_name}",
                )
                if segment is not None:
                    signal_data[cluster_name][file_name] = [segment]
    return signal_data


def recombine_dfs(dfs):
    recombined_dict = {}
    for k in dfs:
        recombined_dict[k] = pd.concat(
                    [df for df in dfs[k]],
                ignore_index=True,
            )
    return recombined_dict


# ---------------------------------------------------------------------------
# Exploratory plots of the normal signals
# ---------------------------------------------------------------------------
def plot_noise_moving_average(normal_data):
    k = list(normal_data.keys())[0]
    df = normal_data[k][0]
    smooth_amplitude = df['Amplitude (V)'].rolling(window=100, center=True, min_periods=1).mean()

    plt.figure(figsize=(10, 5))

    plt.plot(df['Time (s)'], df['Amplitude (V)'], label='Original Noisy', color='lightgray', alpha=0.6)
    plt.plot(df['Time (s)'], smooth_amplitude, label='Smoothed (Moving Average)', color='blue', linewidth=2)

    plt.title('Normal Signal - Moving Average')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (V)')
    plt.legend()
    plt.grid(True)
    save_current_figure("noise_moving_average.png")


def plot_noise_signals(normal_data):
    fig, ax = plt.subplots(figsize=(12, 4))

    for key in normal_data:
        normal_data[key][0].plot(
            x="Time (s)",
            y="Amplitude (V)",
            ax=ax,
            legend=False,
            alpha=0.6,
            linewidth=0.8
        )
    ax.set_title("Normal Signals")
    ax.set_ylabel("Amplitude (V)")
    ax.grid(True)

    plt.tight_layout()
    save_current_figure("noise_signals.png")


def plot_noise_mean_std(normal_data):
    fig, ax = plt.subplots(figsize=(12, 4))
    signals = np.array([
        df[0]["Amplitude (V)"].values
        for df in normal_data.values()
    ])

    # Segments start at different times, so align them on time since segment start.
    time = next(iter(normal_data.values()))[0]["Time (s)"].values
    time = time - time[0]

    mean_signal = signals.mean(axis=0)
    std_signal = signals.std(axis=0)

    ax.plot(time, mean_signal, color="blue", linewidth=2, label="Mean")
    ax.fill_between(
        time,
        mean_signal - std_signal,
        mean_signal + std_signal,
        color="blue",
        alpha=0.3,
        label="±1 Std"
    )
    ax.set_ylabel("Amplitude (V)")
    ax.set_title("Normal Signals")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Time since segment start (s)")
    ax.legend(ncol=4)
    save_current_figure("noise_mean_std.png")


# ---------------------------------------------------------------------------
# FFT / wavelet / mel transform
# ---------------------------------------------------------------------------
def mel_filterbank(fs, n_fft, n_mels):
    """Triangular mel filters, shape (n_mels, n_fft // 2 + 1), and their center frequencies (Hz).

    The usual mel break frequency (700 Hz, tuned for speech at 16 kHz) is scaled
    with the sampling rate. Otherwise, at MHz sampling rates almost every filter
    would fall inside the lowest FFT bin.
    """
    break_freq = 700.0 * fs / 16000.0
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / break_freq)
    mel_to_hz = lambda m: break_freq * (10.0 ** (m / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(0.0, hz_to_mel(fs / 2.0), n_mels + 2))
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    lower, center, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.maximum(0.0, np.minimum(
        (fft_freqs - lower) / (center - lower),
        (upper - fft_freqs) / (upper - center),
    ))
    if (weights.max(axis=1) == 0).any():
        raise ValueError(
            f"{int((weights.max(axis=1) == 0).sum())} mel filters contain no FFT bin; "
            f"increase --mel-n-fft or decrease --mel-n-mels."
        )
    return edges[1:-1], weights


def full_waveform(recording, segment):
    """(amplitude of the whole recording, position of the segment's first sample in it), or None
    when the segment is not an unchanged slice of recording (e.g. the merged noise of --no-pulse-detection)."""
    if recording is None or segment.index[0] not in recording.index:
        return None
    full = recording['Amplitude (V)'].to_numpy(dtype=float)
    start = recording.index.get_loc(segment.index[0])
    if not np.array_equal(full[start:start + len(segment)], segment['Amplitude (V)'].to_numpy(dtype=float)):
        return None
    return full, start


def mel_frame_centers(n_frames):
    """Mel frame centers in samples from the window start. Whole recording: frames centered on
    0, hop, 2 hop, ... (they reach outside the window); window only: frames lie inside the window."""
    return np.arange(n_frames) * MEL_HOP_LENGTH + (0 if FULL_SIGNAL else MEL_WIN_LENGTH / 2)


def stft_image(frames, fs, method):
    """(freqs_hz, image (F, T) in dB) of STFT frames (T, MEL_WIN_LENGTH): Hann window, zero-padded
    to MEL_N_FFT; mel sums the power with the mel filterbank, spectrogram keeps every FFT bin
    (up to --spectrogram-f-max)."""
    power = np.abs(np.fft.rfft(frames * np.hanning(MEL_WIN_LENGTH), n=MEL_N_FFT, axis=1)) ** 2
    if method == 'mel':
        freqs, weights = mel_filterbank(fs, MEL_N_FFT, MEL_N_MELS)
        power = weights @ power.T
    else:
        freqs, power = np.fft.rfftfreq(MEL_N_FFT, 1.0 / fs), power.T
        if args.spectrogram_f_max is not None:
            keep = freqs <= args.spectrogram_f_max * 1e3
            freqs, power = freqs[keep], power[keep]
    return freqs, 10.0 * np.log10(power + 1e-12)


def wavelet_scales(n, dt, wavelet_w=6.0, total_scales=128):
    """Frequencies (Hz, linear from 1 / (n dt) to Nyquist), pywt scales and wavelet name of the
    Morlet CWT ('cmorB-C': B bandwidth, C center frequency)."""
    fs = 1.0 / dt
    freqs = np.linspace(1.0 / (n * dt), fs / 2.0, total_scales)
    wavelet_name = f'cmor1.0-{wavelet_w}'
    scales = pywt.frequency2scale(wavelet_name, freqs) * fs
    return freqs, scales, wavelet_name


def run_transform_df(input_df, method='fft', wavelet_w=6.0, total_scales=128, full=None):
    """full = (amplitude of the whole recording, window start) transforms the whole recording and
    keeps the window's time bins (wavelet / mel); the frequency axis stays that of the window."""
    time = input_df['Time (s)'].values
    amplitude = input_df['Amplitude (V)'].values

    N = len(amplitude)
    dt = time[1] - time[0]
    fs = 1.0 / dt

    if method == 'fft':
        fft_vals = np.fft.rfft(amplitude)
        freqs = np.fft.rfftfreq(N, d=dt)
        magnitude = np.abs(fft_vals) / N

        if N % 2 == 0:
            magnitude[1:-1] *= 2
        else:
            magnitude[1:] *= 2

        return freqs, magnitude

    elif method == 'wavelet':
        freqs, scales, wavelet_name = wavelet_scales(N, dt, wavelet_w, total_scales)

        # 3. Continuous Wavelet Transform
        # cwt_matrix shape: (total_scales, N)
        if full is None:
            cwt_matrix, _ = pywt.cwt(amplitude, scales, wavelet_name, sampling_period=dt)
        else:
            full_amplitude, start = full
            cwt_matrix, _ = pywt.cwt(full_amplitude, scales, wavelet_name, sampling_period=dt, method='fft')
            cwt_matrix = cwt_matrix[:, start:start + N]
        magnitude = np.abs(cwt_matrix)

        return freqs, magnitude

    elif method in STFT_METHODS:
        # STFT with a Hann window, zero-padded to MEL_N_FFT. No edge padding:
        # reflecting the onset at the segment start would add broadband artifacts.
        if full is None:
            frames = np.lib.stride_tricks.sliding_window_view(amplitude, MEL_WIN_LENGTH)[::MEL_HOP_LENGTH]
        else:
            # Frames centered on the window's samples 0, hop, ...; zeros only beyond the recording
            full_amplitude, start = full
            half = MEL_WIN_LENGTH // 2
            padded = np.pad(full_amplitude, half)
            starts = start + mel_frame_centers(-(-N // MEL_HOP_LENGTH))  # frame start in padded = center
            frames = padded[starts[:, None] + np.arange(MEL_WIN_LENGTH)]
        # magnitude shape: (n_mels or n_fft // 2 + 1, T), log power in dB
        return stft_image(frames, fs, method)

    else:
        # chirp is batched over files in run_chirp_transform
        raise ValueError(f"no run_transform_df for method {method}")


# Chirp IF posterior (chirpgp). Time is in us, so the IF state f = g(V) is in MHz.
CHIRP_BATCH = 256
# Jitted chirpgp functions and the fitted model parameters; filled on first use
_CHIRP = {}


def chirp_functions():
    """JAX / chirpgp are imported only for --method chirp: their import and jit are slow."""
    if "smooth" not in _CHIRP:
        import jax
        jax.config.update("jax_enable_x64", True)
        from chirpgp.models import build_chirp_model
        from chirpgp.filters_smoothers import ekf, eks

        def filter_nll(params, xi, dt, ys):
            _, _, m_and_cov, m0, P0, H = build_chirp_model(params)
            return ekf(m_and_cov, H, xi, m0, P0, dt, ys)[2][-1]

        def smooth(params, xi, dt, ys):
            _, _, m_and_cov, m0, P0, H = build_chirp_model(params)
            mfs, Pfs, _ = ekf(m_and_cov, H, xi, m0, P0, dt, ys)
            return eks(m_and_cov, mfs, Pfs, dt)

        # One Xi per signal (--chirp-xi-auto); with a fixed --chirp-xi every entry is the same
        _CHIRP["filter_nll"] = jax.vmap(filter_nll, in_axes=(None, 0, None, 0))
        _CHIRP["smooth"] = jax.jit(jax.vmap(smooth, in_axes=(None, 0, None, 0)))
    return _CHIRP


def chirp_noise_xi(full, onset, scale):
    """Xi of a signal divided by scale whose pulse starts at sample onset of full: variance of the noise
    reference [onset - --pre-guard - --pre-len, onset - --pre-guard) / scale^2, clipped to
    [--chirp-xi-min, 1]. The fixed --chirp-xi without --chirp-xi-auto or with < 32 noise samples."""
    if not CHIRP_XI_AUTO or full is None:
        return args.chirp_xi
    noise = np.asarray(full, dtype=float)[max(onset - args.pre_guard - args.pre_len, 0):
                                          max(onset - args.pre_guard, 0)]
    if len(noise) < 32:
        return args.chirp_xi
    return float(np.clip(noise.var() / scale ** 2, args.chirp_xi_min, 1.0))


def batch_xi(xis, batch):
    """Xi of the signals in batch, padded with 1 to CHIRP_BATCH (the padding rows are all zeros)."""
    out = np.ones(CHIRP_BATCH)
    out[:len(batch)] = np.asarray(xis)[batch]
    return out


def log_chirp_xi(xis, what):
    if CHIRP_XI_AUTO and len(xis):
        xis = np.asarray(xis)
        log(f"  Chirp Xi of {len(xis)} {what}: percentiles 1/10/50/90/99 = "
            f"{np.round(np.percentile(xis, [1, 10, 50, 90, 99]), 5)} "
            f"({int(np.sum(xis == args.chirp_xi))} at the fixed --chirp-xi {args.chirp_xi})")


def chirp_windows(df_lst):
    """Each window minus its mean and divided by its max |amplitude|; returns (windows, scales, dt_us)."""
    windows = np.stack([df['Amplitude (V)'].to_numpy(dtype=float) for df in df_lst])
    windows = windows - windows.mean(axis=1, keepdims=True)
    scales = np.maximum(np.abs(windows).max(axis=1), 1e-12)
    time_values = df_lst[0]['Time (s)'].to_numpy()
    return windows / scales[:, None], scales, (time_values[1] - time_values[0]) * 1e6


def fit_chirp_params(windows, dt_us, xis):
    """MLE of (lam, b, delta, ell, sigma, initial IF), pooled over windows (mean EKF negative
    log-likelihood), starting from --chirp-params. Xi is not fitted (fitted jointly, it collapses to 0
    and the chirp state absorbs the noise): xis holds each window's Xi (--chirp-xi or --chirp-xi-auto)."""
    xis = np.asarray(xis, dtype=float)
    import jax.numpy as jnp
    import jaxopt
    from chirpgp.models import g, g_inv

    filter_nll = chirp_functions()["filter_nll"]
    lam, b, delta, ell, sigma, f0_khz = args.chirp_params

    def unpack(theta):
        # Softplus keeps every parameter positive; theta[5] is the initial IF state V0 (f0 = g(V0) MHz)
        return jnp.concatenate([g(theta[:5]), theta[5:6]])

    def objective(theta):
        return jnp.mean(filter_nll(unpack(theta), xis, dt_us, windows))

    init = g_inv(jnp.array([lam, b, delta, ell, sigma, f0_khz / 1e3]))
    solver = jaxopt.ScipyMinimize(method='L-BFGS-B', jit=True, fun=objective, maxiter=200)
    theta, state = solver.run(init)
    log(f"  Chirp MLE on {len(windows)} windows: mean NLL {float(objective(init)):.1f} -> "
        f"{float(state.fun_val):.1f} ({'converged' if state.success else 'not converged'})")
    if not np.isfinite(float(state.fun_val)) or float(state.fun_val) > float(objective(init)):
        log("  Chirp MLE did not improve on the initial parameters; keeping them")
        theta = init
    return np.asarray(unpack(theta))


def set_chirp_params(signal_data, cluster_data=None):
    """Fit the chirp model once, on onset windows of the training classes (or take --chirp-params).
    cluster_data (the whole recordings) gives each window's noise reference for --chirp-xi-auto."""
    from chirpgp.models import g_inv
    lam, b, delta, ell, sigma, f0_khz = args.chirp_params
    params = np.array([lam, b, delta, ell, sigma, float(g_inv(f0_khz / 1e3))])
    if args.chirp_mle_files > 0:
        items = [(key, file_name, df_lst[0]) for key in TRAIN_CLASSES if key in signal_data
                 for file_name, df_lst in signal_data[key].items()]
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(items), size=min(args.chirp_mle_files, len(items)), replace=False)
        windows, scales, dt_us = chirp_windows([items[i][2] for i in chosen])
        xis = []
        for i, scale in zip(chosen, scales):
            key, file_name, df = items[i]
            recording = (cluster_data or {}).get(key, {}).get(file_name)
            full = full_waveform(recording, df) if CHIRP_XI_AUTO else None
            xis.append(chirp_noise_xi(*full, scale) if full is not None else args.chirp_xi)
        log_chirp_xi(xis, "MLE windows")
        params = fit_chirp_params(windows, dt_us, xis)
    _CHIRP["params"] = params
    log(f"  Chirp parameters: lam={params[0]:.4g}/us, b={params[1]:.4g}, delta={params[2]:.4g}, "
        f"ell={params[3]:.4g} us, sigma={params[4]:.4g}, f0={np.log1p(np.exp(params[5])) * 1e3:.0f} kHz, "
        f"Xi={'per file from the noise before the onset' if CHIRP_XI_AUTO else f'{args.chirp_xi:.4g}'}")


def chirp_if_images(mss, Pss, scales, freqs_mhz):
    """Amplitude-weighted IF posterior: image[f, t] = A_t * P(IF_t in frequency bin f).

    The IF posterior is N(m, P) on the state V and IF = softplus(V), so its density on the
    frequency grid follows exactly by a change of variables. A_t = |(x1, x2)| is the
    smoothed chirp amplitude in volts. mss (B, T, 4), Pss (B, T, 4, 4) -> (B, F, T).
    """
    amplitude = np.hypot(mss[:, :, 0], mss[:, :, 1]) * scales[:, None]       # (B, T)
    mean, std = mss[:, None, :, 2], np.sqrt(Pss[:, None, :, 2, 2])         # (B, 1, T)
    v = np.log(np.expm1(freqs_mhz))[None, :, None]                         # (1, F, 1)
    dv_df = 1.0 / -np.expm1(-freqs_mhz)[None, :, None]
    density = np.exp(-0.5 * ((v - mean) / std) ** 2) / (np.sqrt(2 * np.pi) * std) * dv_df
    return density * (freqs_mhz[1] - freqs_mhz[0]) * amplitude[:, None, :]


def run_chirp_transform(input_dict, full_dict=None, noise_dict=None):
    """run_transform for --method chirp: signals are smoothed in fixed-size jitted batches.

    full_dict (same layout as input_dict, entries (whole recording, window start) or None) smooths
    the whole recording and keeps the window's time steps. The recording is still divided by the
    max |amplitude| inside the window, so the window is scaled exactly as without full_dict.
    noise_dict (same layout and entries) gives the noise reference before each window for
    --chirp-xi-auto; without it every signal uses the fixed --chirp-xi.
    """
    key_lst = list(input_dict)
    df_lst = [df for key in key_lst for df in input_dict[key]]
    windows, scales, dt_us = chirp_windows(df_lst)
    n_window = windows.shape[1]
    # (signal, window start) per window
    signals = [(w, 0) for w in windows]
    if full_dict is not None:
        full_lst = [full for key in key_lst for full in full_dict[key]]
        for i, full in enumerate(full_lst):
            if full is not None:
                recording, start = full
                recording = recording - recording.mean()
                scales[i] = max(np.abs(recording[start:start + n_window]).max(), 1e-12)
                signals[i] = (recording / scales[i], start)
    noise_lst = [full for key in key_lst for full in noise_dict[key]] if noise_dict is not None \
        else [None] * len(windows)
    xis = np.array([chirp_noise_xi(*full, scale) if full is not None else args.chirp_xi
                    for full, scale in zip(noise_lst, scales)])
    log_chirp_xi(xis, "windows")
    freqs_mhz = np.linspace(0, args.chirp_f_max / 1e3, args.chirp_n_freqs + 1)[1:]

    smooth = chirp_functions()["smooth"]
    images = np.empty((len(windows), len(freqs_mhz), n_window))
    # Batch signals of equal length; pad each batch to CHIRP_BATCH so each length is compiled once
    lengths = np.array([len(signal) for signal, _ in signals])
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        for first in range(0, len(indices), CHIRP_BATCH):
            batch = indices[first:first + CHIRP_BATCH]
            padded = np.zeros((CHIRP_BATCH, length))
            padded[:len(batch)] = [signals[i][0] for i in batch]
            mss, Pss = smooth(_CHIRP["params"], batch_xi(xis, batch), dt_us, padded)
            # Keep the window's time steps of each signal
            steps = np.array([signals[i][1] for i in batch])[:, None] + np.arange(n_window)
            rows = np.arange(len(batch))[:, None]
            images[batch] = chirp_if_images(np.asarray(mss)[rows, steps], np.asarray(Pss)[rows, steps],
                                            scales[batch], freqs_mhz)
    magnitude = images.reshape(len(key_lst), -1, len(freqs_mhz), n_window)
    freqs = np.broadcast_to(freqs_mhz * 1e3, magnitude.shape[:2] + freqs_mhz.shape)  # kHz
    return key_lst, np.array(freqs), magnitude


def run_transform(input_dict, method='fft', full_dict=None, **kwargs):
    freqs_lst_lst = []
    magnitude_lst_lst = []
    key_lst = []
    for key, df_lst in input_dict.items():
        freqs_lst, magnitude_lst = [], []
        for i, df in enumerate(df_lst):
            full = full_dict[key][i] if full_dict is not None else None
            freqs, magnitude = run_transform_df(df, method=method, full=full, **kwargs)
            freqs_lst.append(freqs)
            magnitude_lst.append(magnitude)
        key_lst.append(key)
        freqs_lst_lst.append(freqs_lst)
        magnitude_lst_lst.append(magnitude_lst)

    return key_lst, np.array(freqs_lst_lst) /1e3 , np.array(magnitude_lst_lst)


# ---------------------------------------------------------------------------
# --contrast: the pulse relative to the noise just before it
# ---------------------------------------------------------------------------
def noise_window(recording, segment):
    """Samples [onset - --pre-guard - --pre-len, onset - --pre-guard) of the recording, onset being
    the segment's first sample; None if the recording does not start early enough."""
    full = full_waveform(recording, segment)
    if full is None:
        return None
    amplitude, onset = full
    start = onset - args.pre_guard - args.pre_len
    return amplitude[start:start + args.pre_len] if start >= 0 else None


def noise_span(onset):
    """(start, end) sample indices of the --contrast / --wiener noise reference of a pulse starting at
    onset, or None without them or when the recording does not start early enough."""
    start = onset - args.pre_guard - args.pre_len
    return (start, start + args.pre_len) if NOISE_REFERENCE_INPUTS and start >= 0 else None


NOISE_COLOR = "magenta"


def pulse_ratio(full, onset):
    """std of the N samples after onset / std of the noise reference before it ([onset - --pre-guard -
    --pre-len, onset - --pre-guard), clipped at the recording start). NaN with < 32 noise samples."""
    noise = full[max(onset - args.pre_guard - args.pre_len, 0):max(onset - args.pre_guard, 0)]
    if len(noise) < 32:
        return np.nan
    window_std = full[onset:onset + N].std()
    return float(window_std / noise.std()) if noise.std() > 0 else (np.inf if window_std > 0 else 0.0)


def pulse_ratio_threshold(signal_data, cluster_data, keys):
    """--pulse-ratio-quantile of pulse_ratio over the given training-split Normal files."""
    ratios = np.array([pulse_ratio(*full_waveform(cluster_data["normal"][k], signal_data["normal"][k][0]))
                       for k in keys])
    threshold = float(np.nanquantile(ratios, args.pulse_ratio_quantile))
    log(f"  Pulse significance: ratio threshold {threshold:.3f} = {args.pulse_ratio_quantile} quantile over "
        f"{np.isfinite(ratios).sum()} training Normal files (median {np.nanmedian(ratios):.3f})")
    return threshold


def drop_short_pretrigger(signal_data, cluster_data):
    """--contrast / --wiener: remove the files that have no full noise reference before their onset."""
    for cluster, files in signal_data.items():
        recordings = cluster_data.get(cluster, {})
        short = [k for k, df_lst in files.items() if noise_window(recordings.get(k), df_lst[0]) is None]
        for k in short:
            del files[k]
        if short:
            log(f"  --contrast / --wiener: dropped {len(short)} of {len(files) + len(short)} '{cluster}' files with fewer "
                f"than {args.pre_len + args.pre_guard} samples before the onset")


def noise_image(noise, dt, image_method):
    """image_method transform (F, T) of one noise reference on its own, on the frequency axis of the
    N-sample model input: wavelet / chirp magnitude, mel / spectrogram dB, fft magnitude of Hann frames
    (half the reference long) zero-padded to N."""
    if image_method == 'fft':
        frame = args.pre_len // 2
        frames = np.lib.stride_tricks.sliding_window_view(noise, frame)[::max(frame // 4, 1)]
        window = np.hanning(frame)
        return np.abs(np.fft.rfft(frames * window, n=N, axis=1)).T * 2 / window.sum()
    if image_method == 'wavelet':
        _, scales, wavelet_name = wavelet_scales(N, dt)
        cwt_matrix, _ = pywt.cwt(noise, scales, wavelet_name, sampling_period=dt, method='fft')
        return np.abs(cwt_matrix)
    if image_method in STFT_METHODS:
        frames = np.lib.stride_tricks.sliding_window_view(noise, MEL_WIN_LENGTH)[::MEL_HOP_LENGTH]
        return stft_image(frames, 1.0 / dt, image_method)[1]
    raise ValueError(f"no noise image for method {image_method}")


def chirp_noise_images(noises, dt):
    """Chirp IF images (B, F, --pre-len) of noise references, each smoothed on its own like a model window."""
    smooth = chirp_functions()["smooth"]
    freqs_mhz = np.linspace(0, args.chirp_f_max / 1e3, args.chirp_n_freqs + 1)[1:]
    windows = np.stack(noises).astype(float)
    windows -= windows.mean(axis=1, keepdims=True)
    scales = np.maximum(np.abs(windows).max(axis=1), 1e-12)
    windows /= scales[:, None]
    # --chirp-xi-auto: each reference is pure noise, so its own variance (after scaling) is its Xi
    xis = np.clip(windows.var(axis=1), args.chirp_xi_min, 1.0) if CHIRP_XI_AUTO \
        else np.full(len(windows), args.chirp_xi)
    images = np.empty((len(windows), len(freqs_mhz), windows.shape[1]))
    for first in range(0, len(windows), CHIRP_BATCH):
        batch = np.arange(first, min(first + CHIRP_BATCH, len(windows)))
        padded = np.zeros((CHIRP_BATCH, windows.shape[1]))
        padded[:len(batch)] = windows[batch]
        mss, Pss = smooth(_CHIRP["params"], batch_xi(xis, batch), dt * 1e6, padded)
        images[batch] = chirp_if_images(np.asarray(mss)[:len(batch)], np.asarray(Pss)[:len(batch)],
                                        scales[batch], freqs_mhz)
    return images


def noise_reference_db(noises, dt, image_method, pool=1):
    """(files, F) noise level in dB: median over time of each reference's image, after averaging
    pool columns per step as the RNN does with --rnn-time-pool."""
    images = chirp_noise_images(noises, dt) if image_method == 'chirp' else \
        [noise_image(noise, dt, image_method) for noise in noises]
    refs = []
    for image in images:
        if pool > 1:
            image = average_columns(image, pool)[0]
        level = np.median(image, axis=1)
        refs.append(level if image_method in STFT_METHODS else 20.0 * np.log10(level + 1e-8))
    return np.array(refs, dtype=np.float32)


def to_db(image, image_method):
    """Linear magnitude to dB (20 log10); mel / spectrogram are already in dB."""
    return image if image_method in STFT_METHODS else 20.0 * np.log10(np.asarray(image, dtype=float) + 1e-8)


def noise_referenced(magnitude_dict, signal_data, cluster_data, keys_dict, image_method, combine):
    """{cluster: combine(raw transform, pulse dB, noise reference dB)} for every cluster of magnitude_dict
    ((files, segments, F) or (files, segments, F, T)); the reference is broadcast over segments and time."""
    out = {}
    for cluster, keys in keys_dict.items():
        if not len(keys):
            out[cluster] = magnitude_dict[cluster]
            continue
        segments = [signal_data[cluster][k][0] for k in keys]
        noises = [noise_window(cluster_data[cluster][k], s) for k, s in zip(keys, segments)]
        dt = segments[0]["Time (s)"].iloc[1] - segments[0]["Time (s)"].iloc[0]
        log(f"  Noise reference ({image_method}) of {len(keys)} '{cluster}' files")
        ref = noise_reference_db(noises, dt, image_method)
        magnitude = np.asarray(magnitude_dict[cluster])
        ref = ref[:, None, :, None] if magnitude.ndim == 4 else ref[:, None, :]
        out[cluster] = combine(magnitude, to_db(magnitude, image_method), ref).astype(np.float32)
    return out


def contrast_features(magnitude_dict, signal_data, cluster_data, keys_dict, image_method):
    """{cluster: pulse dB minus noise reference dB}, same shape as magnitude_dict[cluster]."""
    return noise_referenced(magnitude_dict, signal_data, cluster_data, keys_dict, image_method,
                            lambda raw, pulse_db, ref_db: pulse_db - ref_db)


def wiener_gain(pulse_db, ref_db):
    """Wiener amplitude gain H = S / (S + N) with the signal power estimated as S = P - N: P = 10^(pulse_db / 10)
    is the measured power (signal + noise), N = 10^(ref_db / 10) the noise power before the onset, so
    H = 1 - N / P, clipped to [--wiener-floor, 1]."""
    return np.clip(1.0 - 10.0 ** ((ref_db - pulse_db) / 10.0), args.wiener_floor, 1.0)


def apply_wiener(raw, pulse_db, ref_db, image_method):
    """Wiener-filtered transform in the units of raw: the gain multiplies a linear magnitude (wavelet /
    chirp / fft) directly, so values far below the dB offset of to_db stay exact, and adds 20 log10 H to
    a dB image (mel / spectrogram)."""
    gain = wiener_gain(pulse_db, ref_db)
    if image_method in STFT_METHODS:
        return raw + 20.0 * np.log10(gain)
    return np.asarray(raw, dtype=float) * gain


def wiener_features(magnitude_dict, signal_data, cluster_data, keys_dict, image_method):
    """{cluster: Wiener-filtered transform}, same shape and units as magnitude_dict[cluster]
    (linear magnitude for wavelet / chirp / fft, dB for mel / spectrogram)."""
    out = noise_referenced(magnitude_dict, signal_data, cluster_data, keys_dict, image_method,
                           lambda raw, pulse_db, ref_db: apply_wiener(raw, pulse_db, ref_db, image_method))
    report_wiener(magnitude_dict, out, keys_dict, image_method)
    return out


def report_wiener(raw_dict, filtered_dict, keys_dict, image_method):
    """Per cluster: share of the time-frequency values cut to --wiener-floor and the median attenuation."""
    floor_db = -20.0 * np.log10(args.wiener_floor)
    for cluster, keys in keys_dict.items():
        if not len(keys):
            continue
        raw, filtered = np.asarray(raw_dict[cluster], dtype=float), np.asarray(filtered_dict[cluster], dtype=float)
        if image_method in STFT_METHODS:
            cut_db = raw - filtered
        else:
            nonzero = raw > 0
            cut_db = -20.0 * np.log10(filtered[nonzero] / raw[nonzero])
        print(f"Wiener {cluster}: {np.mean(cut_db >= floor_db - 0.01):.3f} of the values at the floor "
              f"(-{floor_db:.0f} dB), median attenuation {np.median(cut_db):.2f} dB")


def report_contrast(contrast_dict, freq_dict, clusters, name):
    """Mean contrast spectrum (dB, averaged over time) per cluster, and percentiles of each file's
    mean contrast over 0-1000 kHz (how far a hit stands out from the noise before it)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster in clusters:
        values = np.asarray(contrast_dict[cluster])
        if values.size == 0:
            continue
        values = values[:, 0]
        profile = values.mean(axis=-1) if values.ndim == 3 else values   # (files, F)
        freqs = np.asarray(freq_dict[cluster])[0, 0]
        band = freqs <= 1000
        print(f"Contrast {cluster} (dB, mean over 0-1000 kHz): percentiles 1/10/50/90/99 = "
              f"{np.round(np.percentile(profile[:, band].mean(axis=1), [1, 10, 50, 90, 99]), 2)}")
        mean, std = profile.mean(axis=0), profile.std(axis=0)
        color = CLASS_COLORS.get(cluster, "black")
        ax.plot(freqs, mean, color=color, label=display_name(cluster))
        ax.fill_between(freqs, mean - std, mean + std, color=color, alpha=0.15, edgecolor="none")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Pulse - pre-onset noise (dB)")
    ax.set_title(f"Contrast to the noise before the onset ({args.pre_len} samples, guard {args.pre_guard})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_current_figure(name)


def transform_all(signal_data, method, cluster_data=None):
    """cluster_data (the whole recordings) is used by wavelet / mel / chirp with --transform-full-signal."""
    keys_dict = {}
    freq_dict = {}
    magnitude_dict = {}

    if method == 'chirp' and "params" not in _CHIRP:
        set_chirp_params(signal_data, cluster_data)
    use_full = FULL_SIGNAL and method in IMAGE_METHODS and cluster_data is not None
    for key in signal_data:
        log(f"  {method} transform for '{key}' ({len(signal_data[key])} files"
            f"{', whole recordings' if use_full else ''})")
        full_dict = None
        recordings = (cluster_data or {}).get(key, {})
        if use_full or (CHIRP_XI_AUTO and cluster_data is not None):
            full_dict = {file_name: [full_waveform(recordings.get(file_name), df) for df in df_lst]
                         for file_name, df_lst in signal_data[key].items()}
            n_missing = sum(full is None for fulls in full_dict.values() for full in fulls)
            if n_missing:
                log(f"  {n_missing} windows of '{key}' have no matching recording; transforming the window only")
        if method == 'chirp':
            # --chirp-xi-auto needs the recordings for the noise reference even without --transform-full-signal
            keys, freqs, magnitude = run_chirp_transform(signal_data[key], full_dict if use_full else None,
                                                         noise_dict=full_dict if CHIRP_XI_AUTO else None)
        else:
            keys, freqs, magnitude = run_transform(signal_data[key], method=method, full_dict=full_dict)
        keys_dict[key] = keys
        freq_dict[key] = freqs
        magnitude_dict[key] = magnitude
    return keys_dict, freq_dict, magnitude_dict


def average_columns(image, step):
    """Mean over every step consecutive time columns of image (F, T); also returns the first column of each."""
    starts = np.arange(0, image.shape[1], step)
    counts = np.diff(np.append(starts, image.shape[1]))
    return (np.add.reduceat(image, starts, axis=1) / counts).astype(np.float32), starts


def pulse_images(fulls, bounds, dt):
    """RNN inputs: RNN_METHOD image (F, T') of each whole recording in fulls, cropped to its
    (onset, end) in bounds. Same frequency axis and scale as the N-sample images of that method:
    wavelet / chirp magnitude averaged over --rnn-time-pool samples per step, mel / spectrogram power (dB) with
    frames centered on onset, onset + hop, ... Returns (freqs_khz, images)."""
    if RNN_METHOD == 'chirp':
        return chirp_pulse_images(fulls, bounds, dt)
    images = []
    if RNN_METHOD == 'wavelet':
        freqs, scales, wavelet_name = wavelet_scales(N, dt)
        for full, (onset, end) in zip(fulls, bounds):
            cwt_matrix, _ = pywt.cwt(full, scales, wavelet_name, sampling_period=dt, method='fft')
            images.append(average_columns(np.abs(cwt_matrix[:, onset:end]), args.rnn_time_pool)[0])
    else:  # mel / spectrogram
        half = MEL_WIN_LENGTH // 2
        for full, (onset, end) in zip(fulls, bounds):
            centers = np.arange(onset, end, MEL_HOP_LENGTH)
            frames = np.pad(full, half)[centers[:, None] + np.arange(MEL_WIN_LENGTH)]
            freqs, image = stft_image(frames, 1.0 / dt, RNN_METHOD)
            images.append(image.astype(np.float32))
    return freqs / 1e3, images


def chirp_pulse_images(fulls, bounds, dt):
    """pulse_images for chirp: whole recordings smoothed in batches like run_chirp_transform, each
    divided by the max |amplitude| of its pulse; the IF image is kept from onset to end."""
    smooth = chirp_functions()["smooth"]
    freqs_mhz = np.linspace(0, args.chirp_f_max / 1e3, args.chirp_n_freqs + 1)[1:]
    signals, scales, xis = [], np.empty(len(fulls)), np.empty(len(fulls))
    for i, (full, (onset, end)) in enumerate(zip(fulls, bounds)):
        full = full - full.mean()
        scales[i] = max(np.abs(full[onset:end]).max(), 1e-12)
        signals.append(full / scales[i])
        xis[i] = chirp_noise_xi(full, onset, scales[i])
    log_chirp_xi(xis, "RNN pulses")

    images = [None] * len(fulls)
    lengths = np.array([len(signal) for signal in signals])
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        for first in range(0, len(indices), CHIRP_BATCH):
            batch = indices[first:first + CHIRP_BATCH]
            padded = np.zeros((CHIRP_BATCH, length))
            padded[:len(batch)] = [signals[i] for i in batch]
            mss, Pss = smooth(_CHIRP["params"], batch_xi(xis, batch), dt * 1e6, padded)
            mss, Pss = np.asarray(mss), np.asarray(Pss)
            for row, i in enumerate(batch):
                onset, end = bounds[i]
                image = chirp_if_images(mss[row:row + 1, onset:end], Pss[row:row + 1, onset:end],
                                        scales[i:i + 1], freqs_mhz)[0]
                images[i] = average_columns(image, args.rnn_time_pool)[0]
    return freqs_mhz * 1e3, images


def pulse_scalograms(signal_data, cluster_data, keys_dict, ratio_threshold=None):
    """RNN inputs of every file: the onset is the start of its segment, the end is pulse_end_picker
    (onset + N if that fails). With ratio_threshold, a file whose pulse_ratio is not above it has no
    significant pulse and gets onset + N instead of the AIC end ('significant' and 'ratio' record this). Returns dict with 'inputs' (cluster -> [[RNN_METHOD image]] in keys_dict
    order), 'model' (the RNN's inputs: 'inputs', or with --contrast their dB minus the noise reference in
    dB), 'bounds' (cluster -> {file: (onset, end)} in recording samples) and 'freqs' (kHz)."""
    pulse = {"inputs": {}, "model": {}, "bounds": {}, "freqs": None, "significant": {}, "ratio": {}}
    for cluster, keys in keys_dict.items():
        log(f"  Pulse end (AIC) and {RNN_METHOD} pulse images for '{cluster}' ({len(keys)} files)")
        fulls, bounds = [], []
        pulse["significant"][cluster], pulse["ratio"][cluster] = {}, {}
        for k in keys:
            segment = signal_data[cluster][k][0]
            full, onset = full_waveform(cluster_data[cluster][k], segment)
            ratio = pulse_ratio(full, onset)
            # NaN (too little signal before the onset to judge): keep the AIC end
            significant = ratio_threshold is None or not ratio <= ratio_threshold
            pulse["significant"][cluster][k], pulse["ratio"][cluster][k] = significant, ratio
            if not significant:
                fulls.append(full)
                bounds.append((onset, onset + len(segment)))
                continue
            try:
                end = pulse_end_picker(full, onset, cluster_data[cluster][k]['Time (s)'].to_numpy())
            except ValueError as error:
                log(f"  {cluster}/{k}: pulse end not found ({error}); using onset + {N}")
                end = onset + len(segment)
            fulls.append(full)
            bounds.append((onset, end))
        if not keys:
            pulse["inputs"][cluster], pulse["model"][cluster], pulse["bounds"][cluster] = [], [], {}
            continue
        if ratio_threshold is not None:
            n_fixed = sum(not v for v in pulse["significant"][cluster].values())
            log(f"  '{cluster}': {n_fixed} of {len(keys)} files without a significant pulse "
                f"(ratio <= {ratio_threshold:.3f}) use the fixed {N}-sample window")
        dt = segment["Time (s)"].iloc[1] - segment["Time (s)"].iloc[0]
        pulse["freqs"], images = pulse_images(fulls, bounds, dt)
        pulse["inputs"][cluster] = [[image] for image in images]
        pulse["model"][cluster] = pulse["inputs"][cluster]
        if NOISE_REFERENCE_INPUTS:
            # Same transform and time pooling as the pulse, on the noise reference alone
            noises = [full[onset - args.pre_guard - args.pre_len:onset - args.pre_guard]
                      for full, (onset, _) in zip(fulls, bounds)]
            pool = args.rnn_time_pool if RNN_METHOD in LINEAR_IMAGE_METHODS else 1
            refs = noise_reference_db(noises, dt, RNN_METHOD, pool=pool)
            if args.contrast:
                combine = lambda raw, pulse_db, ref_db: pulse_db - ref_db
            else:
                # --wiener: same units as the raw pulse image, so the RNN's own dB conversion still applies
                combine = lambda raw, pulse_db, ref_db: apply_wiener(raw, pulse_db, ref_db, RNN_METHOD)
            pulse["model"][cluster] = [[combine(image, to_db(image, RNN_METHOD), ref[:, None]).astype(np.float32)]
                                       for image, ref in zip(images, refs)]
        pulse["bounds"][cluster] = dict(zip(keys, bounds))
    return pulse


def save_pulse_bounds(pulse, cluster_data, out_dir, n_plots=8, save_plots=True):
    """pulse_bounds.csv (onset / end / duration of every file) and, for the first n_plots files of each
    cluster, the waveform and normalized envelope with the detected onset and end."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for cluster, bounds in pulse["bounds"].items():
        for i, (k, (onset, end)) in enumerate(bounds.items()):
            time_arr = cluster_data[cluster][k]["Time (s)"].to_numpy()
            dt_us = (time_arr[1] - time_arr[0]) * 1e6
            significant = pulse.get("significant", {}).get(cluster, {}).get(k, True)
            rows.append({"cluster": cluster, "file": k, "onset_us": time_arr[onset] * 1e6,
                         "end_us": time_arr[end - 1] * 1e6, "duration_us": (end - onset) * dt_us,
                         "pulse_ratio": pulse.get("ratio", {}).get(cluster, {}).get(k, np.nan),
                         "aic_end": significant})
            if not save_plots or i >= n_plots:
                continue
            amp_arr = cluster_data[cluster][k]["Amplitude (V)"].to_numpy()
            envelope = np.abs(hilbert(amp_arr))
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(time_arr * 1e6, amp_arr, color="black", linewidth=0.7, alpha=0.7, label="AE signal")
            ax.plot(time_arr * 1e6, envelope, color="tab:gray", linewidth=0.8, label="Envelope")
            ax.axvspan(time_arr[onset] * 1e6, time_arr[end - 1] * 1e6, color="tab:orange", alpha=0.2,
                       label=f"Pulse ({(end - onset) * dt_us:.1f} us)")
            ax.axvline(time_arr[onset] * 1e6, color="blue", linestyle="--", label="Onset")
            ax.axvline(time_arr[end - 1] * 1e6, color="red", linestyle="--",
                       label="End (AIC)" if significant else f"End (fixed {N}, no significant pulse)")
            ax.set_xlabel(r"Time ($\mu s$)")
            ax.set_ylabel("Amplitude (V)")
            ax.set_title(f"{cluster}/{k}")
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            path = os.path.join(out_dir, cluster, f"{k}.png")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fig.savefig(path, dpi=120)
            plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "pulse_bounds.csv"), index=False)
    for cluster, durations in table.groupby("cluster")["duration_us"]:
        print(f"Pulse duration {cluster} (us): percentiles 1/10/50/90/99 = "
              f"{np.round(np.percentile(durations, [1, 10, 50, 90, 99]), 1)}")


# Time columns of the whole-recording images in the figures (averaged down to at most this many)
FULL_IMAGE_COLUMNS = 600


def full_recording_images(recordings, image_method):
    """Figure panel images of whole recordings (list of DataFrames): list of (time_s, freqs_khz, image)
    with image (F, T') on the same frequency axis / scale as the model's wavelet / mel / chirp input."""
    if image_method == 'chirp':
        return chirp_full_images(recordings)
    images = []
    for df in recordings:
        time_s = df['Time (s)'].to_numpy()
        amplitude = df['Amplitude (V)'].to_numpy(dtype=float)
        dt = time_s[1] - time_s[0]
        if image_method == 'wavelet':
            freqs, scales, wavelet_name = wavelet_scales(N, dt)
            cwt_matrix, _ = pywt.cwt(amplitude, scales, wavelet_name, sampling_period=dt, method='fft')
            image, centers = np.abs(cwt_matrix), np.arange(len(amplitude))
        elif image_method in STFT_METHODS:
            # Frames centered on every hop of the recording, as with --transform-full-signal
            half = MEL_WIN_LENGTH // 2
            centers = np.arange(0, len(amplitude), MEL_HOP_LENGTH)
            frames = np.pad(amplitude, half)[centers[:, None] + np.arange(MEL_WIN_LENGTH)]
            freqs, image = stft_image(frames, 1.0 / dt, image_method)
        else:
            raise ValueError(f"no whole-recording image for method {image_method}")
        pooled, starts = average_columns(image, math.ceil(image.shape[1] / FULL_IMAGE_COLUMNS))
        images.append((time_s[centers[starts]], freqs / 1e3, pooled))
    return images


def chirp_full_images(recordings):
    """chirp IF image of whole recordings, batched like run_chirp_transform. Each recording is divided
    by its own max |amplitude| (not the window's) and the image keeps every step-th time step."""
    smooth = chirp_functions()["smooth"]
    freqs_mhz = np.linspace(0, args.chirp_f_max / 1e3, args.chirp_n_freqs + 1)[1:]
    signals, scales, xis = [], np.empty(len(recordings)), np.full(len(recordings), args.chirp_xi)
    for i, df in enumerate(recordings):
        amplitude = df['Amplitude (V)'].to_numpy(dtype=float)
        amplitude = amplitude - amplitude.mean()
        scales[i] = max(np.abs(amplitude).max(), 1e-12)
        signals.append(amplitude / scales[i])
        if CHIRP_XI_AUTO:
            # Figure only, no onset here: robust noise std of the whole recording (MAD), which the pulse
            # barely moves because it covers a small part of the recording
            sigma = 1.4826 * np.median(np.abs(signals[i] - np.median(signals[i])))
            xis[i] = np.clip(sigma ** 2, args.chirp_xi_min, 1.0)
    time_values = recordings[0]['Time (s)'].to_numpy()
    dt_us = (time_values[1] - time_values[0]) * 1e6

    images = [None] * len(recordings)
    lengths = np.array([len(signal) for signal in signals])
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        steps = np.arange(0, length, math.ceil(length / FULL_IMAGE_COLUMNS))
        for first in range(0, len(indices), CHIRP_BATCH):
            batch = indices[first:first + CHIRP_BATCH]
            padded = np.zeros((CHIRP_BATCH, length))
            padded[:len(batch)] = [signals[i] for i in batch]
            mss, Pss = smooth(_CHIRP["params"], batch_xi(xis, batch), dt_us, padded)
            batch_images = chirp_if_images(np.asarray(mss)[:len(batch), steps], np.asarray(Pss)[:len(batch), steps],
                                           scales[batch], freqs_mhz)
            for i, image in zip(batch, batch_images):
                images[i] = (recordings[i]['Time (s)'].to_numpy()[steps], freqs_mhz * 1e3,
                             image.astype(np.float32))
    return images


def full_image_dict(recordings_by_key, use_rnn):
    """{image method: {file key: whole-recording image}} for the figure panels: the run's method
    (wavelet / mel / chirp) and, for the RNN, RNN_METHOD. Empty without --plot-full-image."""
    needed = set()
    if args.plot_full_image:
        needed |= {method} & set(IMAGE_METHODS)
        needed |= {RNN_METHOD} if use_rnn else set()
    keys = list(recordings_by_key)
    return {image_method: dict(zip(keys, full_recording_images([recordings_by_key[k] for k in keys], image_method)))
            for image_method in needed}


def image_colorbar_and_title(fig, spec_ax, mesh, label, title):
    """Horizontal colorbar above the image (with the panel title above it), so the image keeps the
    full width and its time axis lines up with the waveform panel above."""
    cax = make_axes_locatable(spec_ax).append_axes("top", size="4%", pad=0.08)
    fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.tick_params(labelsize=8)
    cax.set_title(f"{title}  [{label}]", fontsize=12, pad=4)


def image_plot_f_max(image_method):
    return 1000


def draw_full_image_panel(fig, spec_ax, full_image, window_s, image_method, x_lim=None, input_name="Model input",
                          noise_s=None):
    """Whole-recording image with the model input [window_s[0], window_s[1]] (seconds) boxed, and the
    --contrast noise reference noise_s (seconds) in a dotted box."""
    time_s, freqs, image = full_image
    linear = image_method in LINEAR_IMAGE_METHODS
    mesh = spec_ax.pcolormesh(time_s, freqs, image, shading="auto", cmap="turbo", vmin=0 if linear else None)
    mark_band_lines(spec_ax)
    image_colorbar_and_title(fig, spec_ax, mesh, "Magnitude" if linear else "Power (dB)",
                             f"{IMAGE_TITLES[image_method]} of the whole recording "
                             f"({(window_s[1] - window_s[0]) * 1e6:.1f} us boxed)")
    f_max = image_plot_f_max(image_method)
    f_top = min(f_max, float(freqs.max()))
    spec_ax.add_patch(mpatches.Rectangle((window_s[0], 0), window_s[1] - window_s[0], f_top, fill=False,
                                         edgecolor="white", linewidth=1, linestyle="--", label=input_name))
    if noise_s is not None:
        spec_ax.add_patch(mpatches.Rectangle((noise_s[0], 0), noise_s[1] - noise_s[0], f_top, fill=False,
                                             edgecolor=NOISE_COLOR, linewidth=1, linestyle=":",
                                             label="Noise reference"))
    spec_ax.set_ylim(0, f_max)
    if x_lim is not None:
        spec_ax.set_xlim(x_lim)
    spec_ax.set_xlabel('Time (s)', fontsize=12)
    spec_ax.set_ylabel('Frequency (kHz)', fontsize=12)
    spec_ax.legend(loc="upper right", fontsize=8)


def plot_fft_transformation(i, axs, key, freqs, mags):
    freq = freqs[:,i,:].mean(axis=0)
    mag = mags[:,i,:].mean(axis=0)
    mag_std = mags[:,i,:].std(axis=0)
    color_map = CLASS_COLORS
    if PULSE_DETECTION_BOOL:
        label = ' (onset window)'
    elif i==0:
        label = r' (0-50$\mu$ Sec)'
    else:
        label = r' (50-100$\mu$ Sec)'

    axs[i].plot(freq, mag, alpha=0.9, label=display_name(key) + label, color=color_map.get(key, 'black'), linestyle='-', linewidth=1.5)
    axs[i].fill_between(freq, mag - mag_std, mag + mag_std,
            alpha=0.15, color=color_map.get(key, 'black'), edgecolor='none')
    axs[i].set_xlim(0, 1000)
    axs[i].set_ylim(0, 0.014)
    axs[i].set_title('Spectrum Comparison of Normal, Gassing, and Cracking Signals')
    axs[i].set_xlabel('Frequency (kHz)')
    axs[i].set_ylabel('Magnitude (V)')
    axs[i].grid(True)
    axs[i].legend()


def image_time_axis_us(method, n_bins, t_start, t_end):
    if method in STFT_METHODS:
        # Frame centers of the N-sample segment
        return t_start + mel_frame_centers(n_bins) * (t_end - t_start) / N
    return np.linspace(t_start, t_end, n_bins)


def plot_spectra_by_predicted_class(freq_dict, magnitude_dict, keys_dict, result_dict, cluster,
                                    method, out_dir, class_names=None):
    """Mean FFT spectrum / time-frequency image of the files each model assigns to each class.
    class_names defaults to the training classes; pass OUTPUT_CLASS_NAMES to include 'Unknown'."""
    os.makedirs(out_dir, exist_ok=True)
    class_names = AR_CLASS_NAMES if class_names is None else class_names
    color_map = {i: CLASS_COLORS.get(c.lower(), "gray") for i, c in enumerate(class_names)}
    freqs = np.asarray(freq_dict[cluster])[:, 0]       # (files, F)
    mags = np.asarray(magnitude_dict[cluster])[:, 0]   # (files, F) or (files, F, T)
    frequency = freqs.mean(axis=0)

    for m in result_dict:
        # One onset segment per file: its prediction is the file's class
        predicted = np.array([result_dict[m][key][0] for key in keys_dict[cluster]])
        counts = np.bincount(predicted, minlength=len(class_names))
        log(f"  {m} predicted class counts: "
            + ", ".join(f"{name}={count}" for name, count in zip(class_names, counts)))

        if method == "fft":
            fig, ax = plt.subplots(figsize=(6, 4))
            for class_id, class_name in enumerate(class_names):
                if counts[class_id] == 0:
                    continue
                mag = mags[predicted == class_id].mean(axis=0)
                mag_std = mags[predicted == class_id].std(axis=0)
                ax.plot(frequency, mag, alpha=0.9, color=color_map[class_id], linewidth=1.5,
                        label=f"Predicted {class_name} (n={counts[class_id]})")
                ax.fill_between(frequency, mag - mag_std, mag + mag_std,
                                alpha=0.15, color=color_map[class_id], edgecolor='none')
            ax.set_xlim(0, 1000)
            ax.set_ylim(0, 0.014)
            ax.set_title(f"{m}: spectrum by predicted class ({cluster})")
            ax.set_xlabel('Frequency (kHz)')
            ax.set_ylabel('Magnitude (V)')
            ax.grid(True)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{m}_fft_spectra.png"), dpi=150)
            plt.close(fig)

        else:
            # Row 0: mean over the files of each predicted class, row 1: max over them
            row_specs = [("Mean", np.mean), ("Max", np.max)]
            time_us = image_time_axis_us(method, mags.shape[2], 0, N * SAMPLE_INTERVAL_US)
            fig, axes = plt.subplots(len(row_specs), len(class_names),
                                     figsize=(5 * len(class_names), 4 * len(row_specs)), sharey=True,
                                     constrained_layout=True, squeeze=False)

            for row, (stat_name, stat_fn) in enumerate(row_specs):
                class_images = {
                    class_id: stat_fn(mags[predicted == class_id], axis=0)
                    for class_id in range(len(class_names)) if counts[class_id] > 0
                }
                # Separate color scale per row: max values are far above the means
                if method in LINEAR_IMAGE_METHODS:
                    vmin, vmax = 0, max(float(np.nanmax(list(class_images.values()))), 1e-12)
                else:
                    vmin = float(np.nanmin(list(class_images.values())))
                    vmax = float(np.nanmax(list(class_images.values())))

                mesh = None
                for class_id, ax in enumerate(axes[row]):
                    ax.set_title(f"Predicted {class_names[class_id]} (n={counts[class_id]}, "
                                 f"{stat_name.lower()})")
                    ax.set_xlabel("Time (us)")
                    ax.set_xlim(time_us[0], time_us[-1])
                    if class_id not in class_images:
                        ax.text(0.5, 0.5, "no files", ha="center", va="center", transform=ax.transAxes)
                        continue
                    mesh = ax.pcolormesh(time_us, frequency, class_images[class_id], shading="auto",
                                         cmap="turbo", vmin=vmin, vmax=vmax)
                    mark_band_lines(ax)
                axes[row, 0].set_ylabel("Frequency (kHz)")
                if mesh is not None:
                    fig.colorbar(mesh, ax=axes[row].tolist(), location="right", pad=0.04, shrink=0.9,
                                 label=f"{stat_name} magnitude" if method in LINEAR_IMAGE_METHODS else f"{stat_name} power (dB)")
            axes[0, 0].set_ylim(0, image_plot_f_max(method))
            fig.suptitle(f"{m}: {IMAGE_TITLES[method]}s by predicted class ({cluster})")
            fig.savefig(os.path.join(out_dir, f"{m}_{method}_by_class.png"), dpi=150)
            plt.close(fig)


def plot_spectra(freq_dict, magnitude_dict, method):
    if method == "fft":
        plot_keys = [key for key in TRAIN_CLASSES if key in freq_dict]
        n_segments = min(np.asarray(freq_dict[key]).shape[1] for key in plot_keys)
        fig, ax = plt.subplots(n_segments, 1, figsize=(6, 4 * n_segments), squeeze=False)
        ax = ax[:, 0]

        for key in plot_keys:
            plot_fft_transformation(0, ax, key, freq_dict[key], magnitude_dict[key])
            if n_segments > 1 and key != "normal":
                plot_fft_transformation(1, ax, key, freq_dict[key], magnitude_dict[key])

        ax[0].set_title(
            f"Spectrum Comparison of {', '.join(AR_CLASS_NAMES)} Signals"
        )
        if n_segments > 1:
            ax[1].set_title("Spectrum Comparison of Decay Signals")
        plt.tight_layout()
        save_current_figure("fft_spectra.png")

    elif method in IMAGE_METHODS:
        # Row 0: mean over files, row 1: max over files
        row_specs = [("Mean", np.mean), ("Max", np.max)]
        figure_shape = (len(row_specs), len(TRAIN_CLASSES))
        figure_size = (5 * len(TRAIN_CLASSES), 4 * len(row_specs))
        window_us = N * SAMPLE_INTERVAL_US   # model input length (was fixed at 50 us, i.e. N = 500)
        if PULSE_DETECTION_BOOL:
            panel_specs = [
                (col, key, 0, "Normal" if key == "normal" else f"{display_name(key)} onset window", 0, window_us)
                for col, key in enumerate(TRAIN_CLASSES)
            ]
        else:
            panel_specs = [
                (col, key, 0, f"{display_name(key)} (0–{window_us:g} us)", 0, window_us)
                for col, key in enumerate(TRAIN_CLASSES)
            ]
        fig, axes = plt.subplots(
            *figure_shape,
            figsize=figure_size,
            sharey=True,
            constrained_layout=True,
            squeeze=False,
        )

        for row, (stat_name, stat_fn) in enumerate(row_specs):
            panels = []
            vmin, vmax = np.inf, -np.inf

            for col, key, segment, title, t_start, t_end in panel_specs:
                freqs = np.asarray(freq_dict[key])
                mags = np.asarray(magnitude_dict[key])

                if segment >= freqs.shape[1] or segment >= mags.shape[1]:
                    raise ValueError(f"Segment index {segment} is not present for {key}.")

                #  magnitude
                frequency = freqs[:, segment, :].mean(axis=0)
                image_data = stat_fn(mags[:, segment, :, :], axis=0)

                # 500
                time_us = image_time_axis_us(method, image_data.shape[1], t_start, t_end)

                vmin = min(vmin, float(np.nanmin(image_data)))
                vmax = max(vmax, float(np.nanmax(image_data)))
                panels.append((col, f"{title} ({stat_name.lower()})", time_us, frequency, image_data))

            if method in LINEAR_IMAGE_METHODS:
                # Magnitude scale starting at zero
                vmin = 0
                vmax = vmax if vmax > 0 else 1

            mesh = None
            for col, title, time_us, frequency, image_data in panels:
                ax = axes[row, col]
                mesh = ax.pcolormesh(
                    time_us,
                    frequency,
                    image_data,
                    shading="auto",
                    cmap="turbo",
                    vmin=vmin,
                    vmax=vmax,
                )
                mark_band_lines(ax)
                ax.set_title(title)
                ax.set_xlabel("Time (us)")
                ax.set_ylabel("Frequency (kHz)")

            # Separate color scale per row: max values are far above the means
            fig.colorbar(
                mesh,
                ax=axes[row].tolist(),
                label=f"{stat_name} magnitude" if method in LINEAR_IMAGE_METHODS else f"{stat_name} power (dB)",
                location="right",
                pad=0.04,
                shrink=0.9,
            )

        axes[0, 0].set_ylim(0, image_plot_f_max(method))
        fig.suptitle(f"{IMAGE_TITLES[method]}s")
        save_current_figure({"wavelet": "wavelet_scalograms.png", "mel": "mel_spectrograms.png",
                             "spectrogram": "spectrograms.png",
                             "chirp": "chirp_if_posteriors.png"}[method])


def compute_p90_point(magnitude_dict):
    p90_array = []
    for k in magnitude_dict:
        if k in TRAIN_CLASSES:
            image_arr = magnitude_dict[k][:, 0].mean(axis=0)
            p90 = np.percentile(image_arr, 90)
            p90_array.append(image_arr > p90)

    return np.array(p90_array).any(axis=0)


def select_features(magnitude_dict, method, p90_point):
    magnitude_input_dict = {}
    if method == 'fft':
        for k in magnitude_dict:
            magnitude_input_dict[k] = magnitude_dict[k]
    else:
        for k in magnitude_dict:
            magnitude_input_dict[k] = magnitude_dict[k][:, :, p90_point]
    return magnitude_input_dict


def fit_feature_pca(X_train):
    """--pca: standardization + PCA fitted on the training feature vectors (after the P90 mask)."""
    if args.pca >= 1:
        n_components = int(min(args.pca, X_train.shape[0], X_train.shape[1]))
        pca = PCA(n_components=n_components, random_state=42)
    else:
        pca = PCA(n_components=args.pca, svd_solver="full", random_state=42)
    model = make_pipeline(StandardScaler(), pca).fit(X_train)
    explained = pca.explained_variance_ratio_
    log(f"  --pca: {X_train.shape[1]} features -> {pca.n_components_} components "
        f"(explained variance {explained.sum():.3f}; first 5: {np.round(explained[:5], 3)})")
    return model


def pca_features(magnitude_input_dict, feature_pca):
    """Feature vectors (files, segments, F) of every cluster projected on the --pca components."""
    out = {}
    for k, v in magnitude_input_dict.items():
        v = np.asarray(v)
        if v.size == 0:
            out[k] = np.zeros((*v.shape[:-1], feature_pca[-1].n_components_), dtype=np.float32)
            continue
        flat = feature_pca.transform(v.reshape(-1, v.shape[-1]).astype(float))
        out[k] = flat.reshape(*v.shape[:-1], flat.shape[-1]).astype(np.float32)
    return out


def plot_p90_mask(p90_point, N):
    time_us = np.linspace(0, 250, N)

    plt.figure(figsize=(6, 6))

    binary_cmap = ListedColormap(["#1f77b4", "#ff7f0e"])

    plt.imshow(
        p90_point.astype(int),
        aspect="auto",
        origin="lower",
        cmap=binary_cmap,
        extent=[time_us[0], time_us[-1], 0, 5000],
        vmin=0,
        vmax=1,
    )

    mark_band_lines(plt.gca())
    plt.ylim([0, 2000])
    plt.xlabel(r"Time ($\mu s$)")
    plt.ylabel("Frequency (kHz)")
    plt.title("P90 Activation Mask over Time (Binary)")

    plt.gca().set_box_aspect(1)

    cbar = plt.colorbar(ticks=[0, 1], shrink=0.8)
    cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
    cbar.set_ticklabels(["False (0)", "True (1)"])

    plt.tight_layout()
    save_current_figure("p90_mask.png")


# ---------------------------------------------------------------------------
# AR model
# ---------------------------------------------------------------------------
def conditional_ar_design(sequence, order):
    sequence = np.asarray(sequence, dtype=float)
    target = sequence[order:]
    lagged = [sequence[order - lag : len(sequence) - lag] for lag in range(1, order + 1)]
    design = np.column_stack([np.ones(len(target)), *lagged])
    return design, target


def fit_gaussian_ar_mle(sequences, order):
    designs_and_targets = [conditional_ar_design(sequence, order) for sequence in sequences]
    design = np.vstack([item[0] for item in designs_and_targets])
    target = np.concatenate([item[1] for item in designs_and_targets])

    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    innovation_variance = max(np.mean(residual**2), np.finfo(float).eps)
    return coefficients, innovation_variance


def gaussian_ar_log_likelihood(sequence, coefficients, innovation_variance, order):
    design, target = conditional_ar_design(sequence, order)
    residual = target - design @ coefficients
    mean_squared_error = np.mean(residual**2)
    return -0.5 * (1/len(residual)) * (np.log(2 * np.pi * innovation_variance) + mean_squared_error / innovation_variance)


def run_ar_model(signal_data, cluster_data, sample_key_to_index, train_idx, valid_idx, test_idx):
    ar_class_sources = [
        signal_data[c] if c == "normal" else recombine_dfs(signal_data[c])
        for c in TRAIN_CLASSES
    ]
    merged_cluster_data = {}
    for c in TRAIN_CLASSES:
        merged_cluster_data |= cluster_data[c]
    ar_sequences = []
    ar_labels = []
    ar_sample_indices = []
    file_key_lst = []
    full_sequences = []
    for class_id, class_sources in enumerate(ar_class_sources):
        for file_key, dataframe in class_sources.items():
            if isinstance(dataframe, list):
                if not dataframe:
                    continue
                if not all(isinstance(part, pd.DataFrame) for part in dataframe):
                    raise TypeError(
                        f"{AR_CLASS_NAMES[class_id]} / {file_key}: "
                        "It is not a list of dataframes."
                    )
                dataframe = pd.concat(dataframe, ignore_index=True)
            sequence = dataframe["Amplitude (V)"].to_numpy(dtype=float)
            if len(sequence) > AR_ORDER and np.isfinite(sequence).all():
                file_key_lst.append(file_key)
                ar_sequences.append(sequence)
                full_sequences.append(merged_cluster_data[file_key])
                ar_labels.append(class_id)
                ar_sample_indices.append(sample_key_to_index[(class_id, file_key)])

    ar_labels = np.asarray(ar_labels)
    ar_sample_indices = np.asarray(ar_sample_indices)
    ar_train_idx = train_idx
    ar_valid_idx = valid_idx
    ar_test_idx = test_idx
    train_sequences = [ar_sequences[index] for index in ar_train_idx]
    test_sequences = [ar_sequences[index] for index in ar_test_idx]
    test_filekeys = [file_key_lst[index] for index in ar_test_idx]
    test_full_sequence = [full_sequences[index] for index in ar_test_idx]
    ar_y_train = ar_labels[ar_train_idx]
    ar_y_test = ar_labels[ar_test_idx]

    ar_class_models = {}
    for class_id, class_name in enumerate(AR_CLASS_NAMES):
        class_train_sequences = [
            sequence for sequence, label in zip(train_sequences, ar_y_train)
            if label == class_id
        ]
        ar_class_models[class_id] = fit_gaussian_ar_mle(class_train_sequences, AR_ORDER)

    ar_log_likelihoods = np.array([
        [
            gaussian_ar_log_likelihood(sequence, *ar_class_models[class_id], AR_ORDER)
            for class_id in range(len(AR_CLASS_NAMES))
        ]
        for sequence in test_sequences
    ])
    ar_y_pred = ar_log_likelihoods.argmax(axis=1)

    print(f"AR({AR_ORDER}) / ARMA({AR_ORDER}, 0) shared file-level split")
    print(f"Training sequences: {len(ar_train_idx)}; test sequences: {len(ar_test_idx)}")
    print(f"Test accuracy: {accuracy_score(ar_y_test, ar_y_pred):.3f}")
    print(classification_report(
        ar_y_test,
        ar_y_pred,
        labels=np.arange(len(AR_CLASS_NAMES)),
        target_names=AR_CLASS_NAMES,
        zero_division=0,
    ))
    for class_id, class_name in enumerate(AR_CLASS_NAMES):
        coefficients, innovation_variance = ar_class_models[class_id]
        print(f"{class_name}: intercept={coefficients[0]:.6g}, AR coefficients={coefficients[1:]}, "
              f"innovation variance={innovation_variance:.6g}")

    return ar_y_test, ar_log_likelihoods, test_sequences, test_filekeys, test_full_sequence


def class_folder(class_id):
    """Figure subfolder of a predicted class id: "0_normal", ..., "<UNKNOWN_ID>_unknown"."""
    class_id = int(class_id)
    name = OUTPUT_CLASS_NAMES[class_id] if 0 <= class_id < len(OUTPUT_CLASS_NAMES) else "class"
    return f"{class_id}_{name.lower()}"


def save_figs(model, y_test, probs, sequences, filekeys, path_default, max_figs=280,
              frequencies=None, spectra=None, spectrum_ymax=None, full_images=None, windows=None,
              image_method=None):
    """Waveform of each test file. If frequencies / spectra (aligned with filekeys) are given,
    the classified window's FFT spectrum or wavelet / mel / chirp image is drawn below it. With
    full_images / windows (aligned with filekeys; whole-recording images of image_method and the
    model input (start, end) in seconds) the whole-recording image is drawn with the input boxed."""
    plt.rcParams['text.usetex'] = False
    record_accuracy("dataset-test", model, y_test, np.asarray(probs).argmax(axis=1))

    test_result = probs.argmax(axis=1)
    incorrect_indices = np.flatnonzero(np.asarray(y_test) != test_result)[:max_figs]
    log(f" Saving {len(incorrect_indices)} misclassified {model} waveform figures")

    for i in incorrect_indices:
        if spectra is None and full_images is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        else:
            fig, (ax, spec_ax) = plt.subplots(2, 1, figsize=(8, 8))
        
        color = 'red'
            
        label = f"True Class: {AR_CLASS_NAMES[y_test[i]]}, Predicted: {AR_CLASS_NAMES[test_result[i]]}"
        
        time_values = sequences[i]['Time (s)'].to_numpy()
        amplitude_values = sequences[i]['Amplitude (V)'].to_numpy()
        ax.plot(time_values, amplitude_values, label=label, color=color)

        if y_test[i] == 0:
            used_indices = np.flatnonzero(time_values < time_threshold)
            segment_label = "Noise segment used"
            marker_label = "Noise/signal boundary"
            threshold_indices = np.flatnonzero(time_values >= time_threshold)
            marker_time = (
                time_values[threshold_indices[0]]
                if len(threshold_indices)
                else None
            )
        elif PULSE_DETECTION_BOOL:
            try:
                anchor = onset_anchor_index(amplitude_values, time_values)
                onset = onset_picker(amplitude_values, time_values)
            except ValueError as error:
                log(f"  Cannot mark used segment for {filekeys[i]}: {error}")
                used_indices = np.array([], dtype=int)
                marker_time = None
                threshold_marker_time = None
            else:
                used_indices = np.arange(onset, min(onset + N, len(time_values)))
                marker_time = time_values[onset]
                threshold_marker_time = time_values[anchor]
            segment_label = "Onset segment used"
            marker_label = (
                "Detected onset (AIC)"
                if AIC_BOOL
                else "Time threshold (onset)"
            )
        else:
            used_indices = np.flatnonzero(time_values >= time_threshold)
            used_indices = used_indices[:N]
            segment_label = "First post-threshold segment used"
            marker_label = "Time threshold"
            marker_time = (
                time_values[used_indices[0]] if len(used_indices) else None
            )
            threshold_marker_time = None

        if windows is not None:
            # Shade the model's actual input (the RNN's onset-to-end pulse, or the N-sample segment)
            used_indices = np.flatnonzero((time_values >= windows[i][0]) & (time_values <= windows[i][1]))
            marker_time = windows[i][0]
            marker_label = "Detected onset (AIC)" if AIC_BOOL else "Time threshold (onset)"
            segment_label = "Onset segment used"
            if model == "RNN":
                segment_label = "Pulse used (onset to AIC end)"
                ax.axvline(windows[i][1], color="red", linestyle="--", linewidth=1.2, label="Detected end (AIC)")
        if len(used_indices):
            start_index = int(used_indices[0])
            end_index = int(used_indices[-1])
            ax.axvspan(
                time_values[start_index],
                time_values[end_index],
                color="gold",
                alpha=0.3,
                label=segment_label,
            )
            if marker_time is not None:
                ax.axvline(
                    marker_time,
                    color="blue",
                    linestyle="--",
                    linewidth=1.2,
                    label=marker_label,
                )
            if y_test[i] != 0 and PULSE_DETECTION_BOOL and threshold_marker_time is not None:
                ax.axvline(
                    threshold_marker_time,
                    color="orange",
                    linestyle=":",
                    linewidth=1.2,
                    label=(
                        "Envelope peak"
                        if AIC_BOOL
                        else "Time threshold"
                    ),
                )

        # --contrast / --wiener noise reference before the onset (the start of the model input)
        noise_s = None
        if NOISE_REFERENCE_INPUTS and PULSE_DETECTION_BOOL:
            if windows is not None:
                onset = int(np.searchsorted(time_values, windows[i][0]))
            else:
                try:
                    onset = onset_picker(amplitude_values, time_values)
                except ValueError:
                    onset = None
            span = None if onset is None else noise_span(onset)
            if span is not None:
                noise_s = (time_values[span[0]], time_values[span[1] - 1])
                ax.axvspan(*noise_s, color=NOISE_COLOR, alpha=0.2,
                           label=f"Noise reference ({args.pre_len} samples)")

        # Show the full pre-trigger interval, plus the usual 0-300 us view.
        x_left, x_right = min(0.0, float(time_values[0])), 0.00005 * 6
        if len(used_indices):
            x_left = min(x_left, time_values[int(used_indices[0])])
            x_right = max(x_right, time_values[int(used_indices[-1])])
        if noise_s is not None:
            x_left = min(x_left, noise_s[0])
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(-0.08, 0.08)
        ax.grid(True)
        ax.legend()
        ax.set_title("Waveform of " + filekeys[i])
        if full_images is not None:
            draw_full_image_panel(fig, spec_ax, full_images[i], windows[i], image_method, x_lim=ax.get_xlim(),
                                  input_name="Pulse input (onset to AIC end)" if model == "RNN"
                                  else f"Model input ({N} samples)", noise_s=noise_s)
            fig.tight_layout()
        elif spectra is not None:
            draw_spectrum_panel(fig, spec_ax, frequencies[i], spectra[i], color,
                                time_values[1] - time_values[0], spectrum_ymax)
            fig.tight_layout()
        # Folder of the predicted class (the true class is in the figure title)
        path = os.path.join(path_default, model, class_folder(test_result[i]))
        file_name = f"{filekeys[i]}.png"
        save_path = os.path.join(path, file_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Save this figure explicitly, then close it.
        fig.savefig(save_path, dpi=300)
        plt.close(fig) 

# ---------------------------------------------------------------------------
# Spectrum classifiers
# ---------------------------------------------------------------------------
def class_weights(y, n_classes):
    """--sample-weight balanced: n / (n_classes * count) per class (sklearn 'balanced'); None otherwise."""
    if args.sample_weight != "balanced":
        return None
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes).astype(float)
    weights = np.divide(len(y), n_classes * counts, out=np.zeros(n_classes), where=counts > 0)
    log(f"  --sample-weight balanced: class weights {np.round(weights, 3).tolist()} (counts {counts.astype(int).tolist()})")
    return weights


def train_xgboost(X_train, y_train, X_valid, y_valid, X_test, y_test, confirmed_classes):
    xgb_has_cuda = TORCH_DEVICE.type == "cuda" and xgb.build_info().get("USE_CUDA", False)
    xgb_device = "cuda" if xgb_has_cuda else "cpu"
    if TORCH_DEVICE.type == "cuda" and not xgb_has_cuda:
        log("XGBoost build has no CUDA support; using CPU.")
    else:
        log(f"XGBoost device: {xgb_device}")
    xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(np.unique(y_train)),
    n_estimators=1000,        
    max_depth=4,
    learning_rate=0.05,
    early_stopping_rounds=30, 
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=2,           
    reg_lambda=1,        
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
    device=xgb_device,
    )
    weights = class_weights(y_train, len(AR_CLASS_NAMES))
    weight_kwargs = {} if weights is None else {
        "sample_weight": weights[np.asarray(y_train, dtype=int)],
        "sample_weight_eval_set": [weights[np.asarray(y_valid, dtype=int)]],
    }
    xgb_model.fit(
    X_train, 
    y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=False,
    **weight_kwargs,
    )

    print("XGBoost training accuracy:", xgb_model.score(X_train, y_train))
    print("XGBoost test accuracy:", xgb_model.score(X_test, y_test))
    print(classification_report(
        y_test,
        xgb_model.predict(X_test),
        target_names=confirmed_classes,
        zero_division=0,
    ))
    return xgb_model


def tabular_estimator(name):
    """TabPFN / TabICL classifier: in-context learners, so fit only stores the training set."""
    tab_device = args.tab_device
    if tab_device == "auto":
        tab_device = "cuda" if TORCH_DEVICE.type == "cuda" else "cpu"
    log(f"{name} device: {tab_device}")
    if name == "TabPFN":
        from tabpfn import TabPFNClassifier
        # ignore_pretraining_limits: allows > 1000 samples on CPU and > 500 features
        return TabPFNClassifier(device=tab_device, ignore_pretraining_limits=True, random_state=42)
    if name == "TabICL":
        from tabicl import TabICLClassifier
        return TabICLClassifier(device=tab_device, random_state=42)
    raise ValueError(f"unknown tabular model {name}")


def train_tabular(name, X_train, y_train, X_test, y_test, confirmed_classes):
    """TabPFN / TabICL on the same feature vectors as XGBoost (PCA first when they are too long)."""
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    model = tabular_estimator(name)
    if 0 < args.tab_max_features < X_train.shape[1]:
        n_components = min(args.tab_max_features, len(X_train))
        print(f"{name}: PCA {X_train.shape[1]} -> {n_components} features")
        model = make_pipeline(PCA(n_components=n_components, random_state=42), model)
    model.fit(X_train, y_train)

    print(f"{name} training accuracy:", model.score(X_train, y_train))
    print(f"{name} test accuracy:", model.score(X_test, y_test))
    y_pred = model.predict(X_test)
    print(confusion_matrix(y_test, y_pred, labels=np.arange(len(confirmed_classes))))
    print(classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(confirmed_classes)),
        target_names=confirmed_classes,
        zero_division=0,
    ))
    return model


# ---------------------------------------------------------------------------
# SHAP analysis (XGBoost, FFT or wavelet features)
# ---------------------------------------------------------------------------
# XGBoost produces class probabilities as softmax(margin), so SHAP values are
# computed in margin space (log-odds).
SHAP_UNITS = {"XGBoost": "log-odds"}


def compute_xgb_shap(xgb_model, X):
    """Exact TreeSHAP via XGBoost's native pred_contribs (log-odds space).

    Returns (shap_values, base_values) with shapes (n, n_features, n_classes)
    and (n, n_classes). Only trees up to best_iteration are used, matching
    xgb_model.predict when early stopping is on.
    """
    import xgboost as xgb
    booster = xgb_model.get_booster()
    best_iter = getattr(xgb_model, "best_iteration", None)
    iteration_range = (0, best_iter + 1) if best_iter is not None else (0, 0)
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=iteration_range)
    if contribs.ndim == 2:  # binary: (n, F+1) -> (n, F+1, 1)
        contribs = contribs[:, None, :]
    contribs = np.transpose(contribs, (0, 2, 1))  # (n, F+1, C)
    return contribs[:, :-1, :], contribs[:, -1, :]


def compute_shap(model, X, background=None):
    if isinstance(model, XGBClassifier):
        return compute_xgb_shap(model, X)
    raise TypeError(f"SHAP not supported for {type(model).__name__}")


def shap_to_tf_grid(values, p90_point):
    """Scatter per-feature values back onto the (frequency, time) scalogram grid."""
    grid = np.full(p90_point.shape, np.nan)
    grid[p90_point] = values
    return grid


def run_shap_analysis(model, model_name, X, y, confirmed_classes, p90_point, frequency, out_dir,
                      background=None, time_us=None, top_k=20):
    """SHAP figures for one model.

    p90_point=None means FFT features (one per frequency bin); otherwise the
    features are the time-frequency pixels selected by the mask (P90 mask for
    wavelet, all pixels for mel).
    """
    os.makedirs(out_dir, exist_ok=True)
    shap_values, base_values = compute_shap(model, X, background)
    n_classes = shap_values.shape[2]
    class_names = list(confirmed_classes)[:n_classes]
    unit = SHAP_UNITS.get(model_name, "margin")

    # Sanity check: SHAP values + base must reproduce predict_proba via softmax
    probs = model.predict_proba(X)
    margin = shap_values.sum(axis=1) + base_values
    softmax = np.exp(margin - margin.max(axis=1, keepdims=True))
    softmax /= softmax.sum(axis=1, keepdims=True)
    if n_classes > 1 and not np.allclose(softmax, probs, atol=1e-4):
        log(f"  WARNING: {model_name} SHAP additivity check failed (max diff "
            f"{np.abs(softmax - probs).max():.2e})")

    # Feature names: frequency (FFT) or frequency/time of each selected scalogram pixel (wavelet)
    if p90_point is not None:
        if time_us is None:
            time_us = np.linspace(0, 250, p90_point.shape[1])
        f_idx, t_idx = np.nonzero(p90_point)
        feature_names = [f"{frequency[f]:.0f} kHz, {time_us[t]:.1f} us" for f, t in zip(f_idx, t_idx)]
    else:
        feature_names = [f"{f:.0f} kHz" for f in frequency]
    if len(feature_names) != X.shape[1]:
        raise ValueError(f"{len(feature_names)} feature names for {X.shape[1]} features")

    np.savez_compressed(
        os.path.join(out_dir, "shap_values.npz"),
        shap_values=shap_values, base_values=base_values, X=X, y=y,
        feature_names=np.array(feature_names), class_names=np.array(class_names),
    )

    # 1. Global importance: mean |SHAP| per feature, stacked by class
    mean_abs = np.abs(shap_values).mean(axis=0)  # (F, C)
    order = np.argsort(mean_abs.sum(axis=1))[::-1][:top_k][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(order) + 1.5))
    left = np.zeros(len(order))
    for c in range(n_classes):
        ax.barh(np.arange(len(order)), mean_abs[order, c], left=left, label=class_names[c])
        left += mean_abs[order, c]
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order])
    ax.set_xlabel(f"mean(|SHAP value|)  [{unit}]")
    ax.set_title(f"{model_name} global feature importance (top {len(order)})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "shap_global_importance.png"), dpi=150)
    plt.close(fig)

    # 2. Beeswarm per class
    for c, name in enumerate(class_names):
        explanation = shap.Explanation(
            values=shap_values[:, :, c],
            base_values=base_values[:, c],
            data=X,
            feature_names=feature_names,
        )
        shap.plots.beeswarm(explanation, max_display=top_k, show=False)
        plt.title(f"{model_name} SHAP beeswarm - class '{name}'")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_beeswarm_{name}.png"), dpi=150)
        plt.close("all")

    # Signed mean SHAP for the true class: > 0 pushes toward that class, < 0 against
    signed_true = np.stack([
        shap_values[y == c, :, c].mean(axis=0) if (y == c).any() else np.zeros(shap_values.shape[1])
        for c in range(n_classes)
    ], axis=1)  # (F, C)

    # 3a. FFT features: SHAP profile along the frequency axis
    if p90_point is None:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
        for c in range(n_classes):
            axes[0].plot(frequency, mean_abs[:, c], label=class_names[c])
            axes[1].plot(frequency, signed_true[:, c], label=f"{class_names[c]} samples")
        axes[0].set_ylabel(f"mean |SHAP| [{unit}]")
        axes[0].set_title(f"{model_name}: where in the spectrum the model looks")
        axes[1].axhline(0, color="black", linewidth=0.6)
        axes[1].set_ylabel(f"mean SHAP toward true class [{unit}]")
        axes[1].set_xlabel("Frequency (kHz)")
        for ax in axes:
            ax.legend()
        fig.savefig(os.path.join(out_dir, "shap_spectrum.png"), dpi=150)
        plt.close(fig)

    # 3b. Wavelet features: time-frequency maps
    else:
        # mean |SHAP| per class over all samples: where the model looks
        grids = [shap_to_tf_grid(mean_abs[:, c], p90_point) for c in range(n_classes)]
        vmax = np.nanmax(grids)
        fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4), sharey=True,
                                 constrained_layout=True, squeeze=False)
        for c, ax in enumerate(axes[0]):
            im = ax.pcolormesh(time_us, frequency, np.ma.masked_invalid(grids[c]),
                               shading="auto", cmap="viridis", vmin=0, vmax=vmax)
            mark_band_lines(ax)
            ax.set_title(f"{class_names[c]}: mean |SHAP|")
            ax.set_xlabel(r"Time ($\mu s$)")
            ax.set_ylim([0, 2000])
        axes[0, 0].set_ylabel("Frequency (kHz)")
        fig.colorbar(im, ax=axes[0].tolist(), label=f"mean |SHAP| [{unit}]")
        fig.suptitle(model_name)
        fig.savefig(os.path.join(out_dir, "shap_tf_mean_abs.png"), dpi=150)
        plt.close(fig)

        # signed mean SHAP for the true class: red pushes toward, blue against
        grids = [shap_to_tf_grid(signed_true[:, c], p90_point) for c in range(n_classes)]
        vlim = np.nanmax(np.abs(grids))
        fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4), sharey=True,
                                 constrained_layout=True, squeeze=False)
        for c, ax in enumerate(axes[0]):
            im = ax.pcolormesh(time_us, frequency, np.ma.masked_invalid(grids[c]),
                               shading="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            mark_band_lines(ax, color="black")
            ax.set_title(f"{class_names[c]} samples: mean SHAP toward '{class_names[c]}'")
            ax.set_xlabel(r"Time ($\mu s$)")
            ax.set_ylim([0, 2000])
        axes[0, 0].set_ylabel("Frequency (kHz)")
        fig.colorbar(im, ax=axes[0].tolist(), label=f"mean SHAP [{unit}]")
        fig.suptitle(model_name)
        fig.savefig(os.path.join(out_dir, "shap_tf_signed_true_class.png"), dpi=150)
        plt.close(fig)

    return shap_values, base_values


# ---------------------------------------------------------------------------
# CNN: 1D on the FFT spectrum, 2D on the time-frequency image (wavelet scalogram / mel spectrogram /
# chirp IF posterior)
# ---------------------------------------------------------------------------
def cnn_images(magnitude_dict, method, in_db=False):
    """Full (unmasked) spectra / time-frequency images on a dB scale; mel / spectrogram (and the
    --contrast inputs, in_db=True) are already in dB.

    With --min-max-scale every spectrum / spectrogram is then scaled to [0, 1] by its own
    min and max (a constant input becomes all zeros).
    """
    if method in STFT_METHODS or in_db:
        images = magnitude_dict
    else:
        images = {k: 20.0 * np.log10(v + 1e-8) for k, v in magnitude_dict.items()}
    if not args.min_max_scale:
        return images

    scaled = {}
    for k, v in images.items():
        v = np.asarray(v, dtype=float)
        # v: (files, segments, F) or (files, segments, F, T); scale over the spectrum axes
        axes = tuple(range(2, v.ndim))
        v_min = v.min(axis=axes, keepdims=True)
        v_range = v.max(axis=axes, keepdims=True) - v_min
        scaled[k] = np.divide(v - v_min, v_range, out=np.zeros_like(v), where=v_range > 0)
    return scaled


class SpectrogramNet(nn.Module):
    """ndim=2 for time-frequency images (1, H, W); ndim=1 for FFT spectra (1, F)."""

    def __init__(self, n_classes, ndim=2, kernel_size=3):
        super().__init__()
        conv, batch_norm, max_pool = {
            1: (nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d),
            2: (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d),
        }[ndim]

        def block(c_in, c_out):
            # "same" keeps the length; even kernels get one extra zero on one side
            return [conv(c_in, c_out, kernel_size, padding="same"), batch_norm(c_out), nn.ReLU()]

        # 1D: keep 8 coarse frequency bins, since where a spectral peak sits carries
        # the class information and global average pooling would discard it.
        pooled = 8 if ndim == 1 else 1
        global_pool = nn.AdaptiveAvgPool1d(pooled) if ndim == 1 else nn.AdaptiveAvgPool2d(1)

        self.features = nn.Sequential(
            *block(1, 16), max_pool(2),
            *block(16, 32), max_pool(2),
            *block(32, 64), global_pool,
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * pooled, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def fit_reconstruction_pca(rows, name):
    """--image-pca: PCA (centered, not scaled) on the training rows (n, D); None when off.
    reconstruct_pca(pca, rows) keeps the n_components most dominant components."""
    if args.image_pca <= 0:
        return None
    rows = np.asarray(rows, dtype=np.float32)
    n_components = int(min(args.image_pca, rows.shape[0], rows.shape[1]))
    solver = "randomized" if n_components < 0.8 * min(rows.shape) else "full"
    pca = PCA(n_components=n_components, svd_solver=solver, random_state=42).fit(rows)
    log(f"  --image-pca ({name}): {rows.shape[1]} values per row, {rows.shape[0]} training rows -> "
        f"{n_components} components, explained variance {pca.explained_variance_ratio_.sum():.3f}")
    return pca


def reconstruct_pca(pca, rows):
    """rows (n, D) projected on the PCA components and mapped back (the dominant-component part)."""
    rows = np.asarray(rows, dtype=np.float32)
    if pca is None or len(rows) == 0:
        return rows
    return pca.inverse_transform(pca.transform(rows)).astype(np.float32)


def spec_augment(batch, generator, freq_dim, time_dim, lengths=None):
    """SpecAugment masking (Park et al., 2019), without time warping. In a copy of the standardized batch,
    each sample gets --specaug-freq-masks bands of 0 to --specaug-freq-width x F frequency bins and
    --specaug-time-masks spans of 0 to --specaug-time-width x T time steps set to 0 (= the training mean).
    lengths: true length of each sample along time_dim (RNN padding is never counted)."""
    batch = batch.clone()
    n_freq = batch.shape[freq_dim]
    for i in range(batch.shape[0]):
        sample = batch[i]   # dims of sample are one lower than those of batch
        n_time = int(lengths[i]) if lengths is not None else batch.shape[time_dim]
        for n_masks, width, dim, size in ((args.specaug_freq_masks, args.specaug_freq_width, freq_dim - 1, n_freq),
                                          (args.specaug_time_masks, args.specaug_time_width, time_dim - 1, n_time)):
            max_width = int(width * size)
            if max_width < 1:
                continue
            for _ in range(n_masks):
                w = int(torch.randint(0, max_width + 1, (1,), generator=generator))
                start = int(torch.randint(0, size - w + 1, (1,), generator=generator))
                sample.narrow(dim, start, w).zero_()
    return batch


class SpectrogramCNN:
    """sklearn-style wrapper so the CNN plugs into the XGBoost / TabPFN / TabICL code paths.

    Accepts images (n, H, W) or flattened rows (n, H*W). Inputs are standardized
    with the training-set mean / std. Early stopping on validation loss restores
    the best epoch.
    """

    def __init__(self, image_shape, n_classes, epochs=100, patience=15, batch_size=32, lr=1e-3,
                 kernel_size=3, standardize=True, seed=42):
        self.image_shape = tuple(image_shape)
        self.n_classes = n_classes
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.kernel_size = kernel_size
        self.standardize = standardize
        self.seed = seed

    def _to_tensor(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, int(np.prod(self.image_shape)))
        X = reconstruct_pca(getattr(self, "image_pca_", None), X)   # --image-pca
        X = X.reshape(-1, 1, *self.image_shape)
        return torch.from_numpy((X - self.mean_) / self.std_).to(self.device_)

    def fit(self, X_train, y_train, X_valid, y_valid, checkpoint_path=None):
        """checkpoint_path: also save the best (lowest valid loss) weights to this file and
        reload them from it when training stops."""
        self.device_ = TORCH_DEVICE
        log(f"CNN device: {self.device_}")
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        aug_generator = torch.Generator().manual_seed(self.seed + 1)   # --spec-augment masks
        X_train = np.asarray(X_train, dtype=np.float32)
        # --image-pca: fitted on the training images; _to_tensor reconstructs every input from it
        flat = X_train.reshape(len(X_train), -1)
        self.image_pca_ = fit_reconstruction_pca(flat, "CNN images")
        X_train = reconstruct_pca(self.image_pca_, flat).reshape(X_train.shape)
        if self.standardize:
            self.mean_ = float(X_train.mean())
            self.std_ = float(X_train.std()) or 1.0
        else:
            # Inputs are already scaled (e.g. per-sample min-max to [0, 1])
            self.mean_, self.std_ = 0.0, 1.0

        X_tr = self._to_tensor(X_train)
        y_tr = torch.as_tensor(y_train, dtype=torch.long, device=self.device_)
        X_va = self._to_tensor(X_valid)
        y_va = torch.as_tensor(y_valid, dtype=torch.long, device=self.device_)

        self.model_ = SpectrogramNet(
            self.n_classes, ndim=len(self.image_shape), kernel_size=self.kernel_size
        ).to(self.device_)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        weights = class_weights(y_train, self.n_classes)
        loss_fn = nn.CrossEntropyLoss(
            weight=None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=self.device_)
        )

        best_loss, best_state, best_epoch = np.inf, None, 0
        self.history_ = {"epoch": [], "train_loss": [], "valid_loss": [], "valid_acc": []}
        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            train_loss = 0.0
            for batch in torch.randperm(len(X_tr), generator=generator).split(self.batch_size):
                optimizer.zero_grad()
                batch = batch.to(self.device_)
                inputs = X_tr[batch]
                if args.spec_augment and inputs.dim() == 4:   # (B, 1, F, T) time-frequency images only
                    inputs = spec_augment(inputs, aug_generator, freq_dim=2, time_dim=3)
                loss = loss_fn(self.model_(inputs), y_tr[batch])
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch)
            train_loss /= len(X_tr)

            self.model_.eval()
            with torch.no_grad():
                valid_logits = self.model_(X_va)
                valid_loss = loss_fn(valid_logits, y_va).item()
                valid_acc = (valid_logits.argmax(dim=1) == y_va).float().mean().item()
            for name, value in zip(self.history_, (epoch, train_loss, valid_loss, valid_acc)):
                self.history_[name].append(value)

            if valid_loss < best_loss:
                best_loss, best_epoch = valid_loss, epoch
                best_state = copy.deepcopy(self.model_.state_dict())
                if checkpoint_path is not None:
                    torch.save(best_state, checkpoint_path)
            if epoch == 1 or epoch % 10 == 0:
                log(f"  CNN epoch {epoch:3d}: train loss {train_loss:.4f}, "
                    f"valid loss {valid_loss:.4f}, valid acc {valid_acc:.3f}")
            if epoch - best_epoch >= self.patience:
                log(f"  CNN early stopping at epoch {epoch}")
                break

        if checkpoint_path is not None:
            best_state = torch.load(checkpoint_path, weights_only=True)
            log(f"  Loaded best CNN weights (epoch {best_epoch}) from {checkpoint_path}")
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.best_epoch_ = best_epoch
        log(f"  CNN best epoch {best_epoch} (valid loss {best_loss:.4f})")
        return self

    def predict_proba(self, X):
        X = self._to_tensor(X)
        self.model_.eval()
        with torch.no_grad():
            probs = [torch.softmax(self.model_(batch), dim=1) for batch in X.split(256)]
        return torch.cat(probs).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


def train_cnn(X_train, y_train, X_valid, y_valid, X_test, y_test, confirmed_classes, checkpoint_path=None):
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    cnn_model = SpectrogramCNN(
        image_shape=X_train.shape[1:],
        n_classes=len(confirmed_classes),
        epochs=args.cnn_epochs,
        patience=args.cnn_patience,
        batch_size=args.cnn_batch_size,
        lr=args.cnn_lr,
        kernel_size=args.cnn_kernel,
        standardize=not args.min_max_scale,
    )
    cnn_model.fit(X_train, y_train, X_valid, y_valid, checkpoint_path=checkpoint_path)

    print("CNN training accuracy:", cnn_model.score(X_train, y_train))
    print("CNN test accuracy:", cnn_model.score(X_test, y_test))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, cnn_model.predict(X_test), labels=np.arange(len(confirmed_classes))))
    print(classification_report(
        y_test,
        cnn_model.predict(X_test),
        labels=np.arange(len(confirmed_classes)),
        target_names=confirmed_classes,
        zero_division=0,
    ))
    return cnn_model


# ---------------------------------------------------------------------------
# RNN: bidirectional GRU over the time steps of the pulse scalogram (onset to AIC end)
# ---------------------------------------------------------------------------
class PulseGRU(nn.Module):
    """Input (batch, T, F) padded to the longest pulse; masked mean + max pooling of the GRU
    outputs over the valid time steps, then a linear classifier."""

    def __init__(self, n_freqs, n_classes, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_freqs, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        lengths_on_device = lengths.to(out.device)
        mask = (torch.arange(x.shape[1], device=out.device)[None, :]
                < lengths_on_device[:, None]).unsqueeze(-1)
        mean = (out * mask).sum(dim=1) / lengths_on_device[:, None].to(out.dtype)
        maximum = out.masked_fill(~mask, float("-inf")).max(dim=1).values
        return self.classifier(torch.cat([mean, maximum], dim=1))


class PulseRNN:
    """sklearn-style wrapper around PulseGRU. X is a list of (F, T_i) pulse images of different
    lengths (linear magnitudes, or already dB with to_db=False); they are converted to dB and
    scaled per sample to [0, 1] (min_max) or
    standardized per frequency with the training mean / std. Early stopping on validation loss."""
    variable_length = True  # classify_segments passes a list instead of a flattened array

    def __init__(self, n_classes, hidden=64, layers=2, epochs=100, patience=15, batch_size=32, lr=1e-3,
                 min_max=False, to_db=True, seed=42):
        self.n_classes = n_classes
        self.hidden = hidden
        self.layers = layers
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.min_max = min_max
        self.to_db = to_db
        self.seed = seed

    def _db(self, x):
        x = np.asarray(x, dtype=np.float64).T  # (T, F)
        return 20.0 * np.log10(x + 1e-8) if self.to_db else x

    def _prepare(self, X):
        seqs = []
        for x in X:
            z = reconstruct_pca(getattr(self, "frame_pca_", None), self._db(x))   # --image-pca, (T, F)
            if self.min_max:
                z_range = z.max() - z.min()
                z = (z - z.min()) / z_range if z_range > 0 else np.zeros_like(z)
            else:
                z = (z - self.mean_) / self.std_
            seqs.append(torch.from_numpy(z.astype(np.float32)).to(self.device_))
        return seqs

    def _logits(self, seqs, batch_size=256):
        self.model_.eval()
        with torch.no_grad():
            return torch.cat([self.model_(*self._pad(seqs[i:i + batch_size]))
                              for i in range(0, len(seqs), batch_size)])

    @staticmethod
    def _pad(seqs):
        lengths = torch.as_tensor([len(seq) for seq in seqs], device="cpu")
        return nn.utils.rnn.pad_sequence(seqs, batch_first=True), lengths

    def fit(self, X_train, y_train, X_valid, y_valid, checkpoint_path=None):
        self.device_ = TORCH_DEVICE
        log(f"RNN device: {self.device_}")
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        aug_generator = torch.Generator().manual_seed(self.seed + 1)   # --spec-augment masks
        # --image-pca: fitted on the (dB) time steps of the training pulses; _prepare reconstructs every input
        self.frame_pca_ = None
        self.frame_pca_ = fit_reconstruction_pca(np.concatenate([self._db(x) for x in X_train]),
                                                 "RNN pulse time steps")
        if not self.min_max:
            stacked = np.concatenate([reconstruct_pca(self.frame_pca_, self._db(x)) for x in X_train])
            self.mean_ = stacked.mean(axis=0)
            self.std_ = stacked.std(axis=0) + 1e-6
        seq_tr = self._prepare(X_train)
        y_tr = torch.as_tensor(y_train, dtype=torch.long, device=self.device_)
        seq_va = self._prepare(X_valid)
        y_va = torch.as_tensor(y_valid, dtype=torch.long, device=self.device_)

        self.model_ = PulseGRU(
            seq_tr[0].shape[1], self.n_classes, hidden=self.hidden, layers=self.layers
        ).to(self.device_)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        weights = class_weights(y_train, self.n_classes)
        loss_fn = nn.CrossEntropyLoss(
            weight=None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=self.device_)
        )

        best_loss, best_state, best_epoch = np.inf, None, 0
        self.history_ = {"epoch": [], "train_loss": [], "valid_loss": [], "valid_acc": []}
        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            train_loss = 0.0
            for batch in torch.randperm(len(seq_tr), generator=generator).split(self.batch_size):
                optimizer.zero_grad()
                padded, lengths = self._pad([seq_tr[i] for i in batch])   # (B, T, F)
                if args.spec_augment:
                    padded = spec_augment(padded, aug_generator, freq_dim=2, time_dim=1, lengths=lengths)
                batch_device = batch.to(self.device_)
                loss = loss_fn(self.model_(padded, lengths), y_tr[batch_device])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(batch)
            train_loss /= len(seq_tr)

            valid_logits = self._logits(seq_va)
            valid_loss = loss_fn(valid_logits, y_va).item()
            valid_acc = (valid_logits.argmax(dim=1) == y_va).float().mean().item()
            for name, value in zip(self.history_, (epoch, train_loss, valid_loss, valid_acc)):
                self.history_[name].append(value)

            if valid_loss < best_loss:
                best_loss, best_epoch = valid_loss, epoch
                best_state = copy.deepcopy(self.model_.state_dict())
                if checkpoint_path is not None:
                    torch.save(best_state, checkpoint_path)
            if epoch == 1 or epoch % 10 == 0:
                log(f"  RNN epoch {epoch:3d}: train loss {train_loss:.4f}, "
                    f"valid loss {valid_loss:.4f}, valid acc {valid_acc:.3f}")
            if epoch - best_epoch >= self.patience:
                log(f"  RNN early stopping at epoch {epoch}")
                break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.best_epoch_ = best_epoch
        log(f"  RNN best epoch {best_epoch} (valid loss {best_loss:.4f})")
        return self

    def predict_proba(self, X):
        return torch.softmax(self._logits(self._prepare(X)), dim=1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


def train_rnn(X_train, y_train, X_valid, y_valid, X_test, y_test, confirmed_classes, checkpoint_path=None):
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    rnn_model = PulseRNN(
        n_classes=len(confirmed_classes),
        hidden=args.rnn_hidden,
        layers=args.rnn_layers,
        epochs=args.rnn_epochs,
        patience=args.rnn_patience,
        batch_size=args.rnn_batch_size,
        lr=args.rnn_lr,
        min_max=args.min_max_scale,
        # mel / spectrogram and the --contrast inputs are already in dB
        to_db=RNN_METHOD in LINEAR_IMAGE_METHODS and not args.contrast,
    )
    rnn_model.fit(X_train, y_train, X_valid, y_valid, checkpoint_path=checkpoint_path)

    print("RNN training accuracy:", rnn_model.score(X_train, y_train))
    print("RNN test accuracy:", rnn_model.score(X_test, y_test))
    y_pred = rnn_model.predict(X_test)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, y_pred, labels=np.arange(len(confirmed_classes))))
    print(classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(confirmed_classes)),
        target_names=confirmed_classes,
        zero_division=0,
    ))
    return rnn_model


def plot_cnn_training_history(cnn_model, out_dir, name="CNN"):
    """Train / valid loss (and valid accuracy) per epoch; the dashed line marks the restored best epoch."""
    os.makedirs(out_dir, exist_ok=True)
    history = pd.DataFrame(cnn_model.history_)
    history.to_csv(os.path.join(out_dir, f"{name.lower()}_training_history.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["epoch"], history["train_loss"], label="Train loss", color="tab:blue")
    ax.plot(history["epoch"], history["valid_loss"], label="Valid loss", color="tab:orange")
    ax.axvline(cnn_model.best_epoch_, color="gray", linestyle="--", linewidth=1,
               label=f"Best epoch ({cnn_model.best_epoch_})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(True, alpha=0.3)

    acc_ax = ax.twinx()
    acc_ax.plot(history["epoch"], history["valid_acc"], label="Valid accuracy", color="tab:green",
                alpha=0.6, linewidth=1)
    acc_ax.set_ylabel("Valid accuracy")
    acc_ax.set_ylim(0, 1.05)

    lines = ax.get_legend_handles_labels()
    acc_lines = acc_ax.get_legend_handles_labels()
    ax.legend(lines[0] + acc_lines[0], lines[1] + acc_lines[1], loc="center right")
    ax.set_title(f"{name} training history ({f'{RNN_METHOD} pulse' if name == 'RNN' else method})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name.lower()}_training_loss.png"), dpi=150)
    plt.close(fig)


def classify_segments(models, model_inputs, keys_dict, cluster):
    """model_inputs maps each model name to its own input dict (feature vectors or CNN images)."""
    result_dict = {}
    prob_dict = {}
    entropy_dict = {}
    for m, model in models.items():
        result_dict[m] = {}
        prob_dict[m] = {}
        entropy_dict[m] = {}
        # One predict_proba call for the whole cluster: TabPFN / TabICL redo the in-context pass per call
        keys = keys_dict[cluster]
        segment_lst = [np.asarray(segments) for segments in model_inputs[m][cluster]][:len(keys)]
        if getattr(model, "variable_length", False):
            all_probs = model.predict_proba([x for s in segment_lst for x in s])
        else:
            all_probs = model.predict_proba(np.concatenate([s.reshape(len(s), -1) for s in segment_lst]))
        offsets = np.cumsum([0] + [len(s) for s in segment_lst])
        for key, start, stop in zip(keys, offsets[:-1], offsets[1:]):
            probs = all_probs[start:stop]
            prob_dict[m][key] = list(probs)
            entropy_dict[m][key] = entropy(probs[-1], base=2)
            result_dict[m][key] = probs.argmax(axis=1)
    return result_dict, prob_dict, entropy_dict


def draw_spectrum_panel(fig, spec_ax, frequency, spectrum, color, dt, spectrum_ymax=None,
                        pulse_duration_us=None):
    """FFT spectrum (1D, y-axis [0, spectrum_ymax or this spectrum's max]) or wavelet / mel / chirp
    image (2D) of the classified window, drawn on spec_ax. pulse_duration_us: the image is the RNN's
    RNN_METHOD image of the detected pulse, which spans that many us."""
    spectrum = np.asarray(spectrum)
    if spectrum.ndim == 1:
        spec_ax.plot(frequency, spectrum, color=color, linewidth=1.2)
        spec_ax.set_xlim(0, 1000)
        spectrum_max = spectrum_ymax if spectrum_ymax is not None else float(np.nanmax(spectrum))
        spec_ax.set_ylim(0, spectrum_max if spectrum_max > 0 else 1)
        spec_ax.set_xlabel('Frequency (kHz)', fontsize=12)
        spec_ax.set_ylabel('Magnitude (V)', fontsize=12)
        spec_ax.grid(True, linestyle='--', alpha=0.5)
        spec_ax.set_title('FFT spectrum of classified window', fontsize=12)
    elif pulse_duration_us is not None:
        time_us = np.linspace(0, pulse_duration_us, spectrum.shape[1])
        linear = RNN_METHOD in LINEAR_IMAGE_METHODS
        mesh = spec_ax.pcolormesh(time_us, frequency, spectrum, shading="auto", cmap="turbo",
                                  vmin=0 if linear else None)
        mark_band_lines(spec_ax)
        image_colorbar_and_title(fig, spec_ax, mesh, "Magnitude" if linear else "Power (dB)",
                                 f"{IMAGE_TITLES[RNN_METHOD]} of detected pulse (RNN input)")
        spec_ax.set_ylim(0, image_plot_f_max(RNN_METHOD))
        spec_ax.set_xlabel('Time since onset (us)', fontsize=12)
        spec_ax.set_ylabel('Frequency (kHz)', fontsize=12)
    else:
        time_us = image_time_axis_us(method, spectrum.shape[1], 0, N * dt * 1e6)
        mesh = spec_ax.pcolormesh(time_us, frequency, spectrum, shading="auto", cmap="turbo",
                                  vmin=0 if method in LINEAR_IMAGE_METHODS else None)
        mark_band_lines(spec_ax)
        image_colorbar_and_title(fig, spec_ax, mesh,
                                 "Magnitude" if method in LINEAR_IMAGE_METHODS else "Power (dB)",
                                 f"{IMAGE_TITLES[method]} of classified window")
        spec_ax.set_ylim(0, image_plot_f_max(method))
        spec_ax.set_xlabel('Time since window start (us)', fontsize=12)
        spec_ax.set_ylabel('Frequency (kHz)', fontsize=12)


def region_spectrum_kwargs(model, cluster, key, index, freq_dict, magnitude_dict, pulse, full_images):
    """Spectrum panel (and pulse window for the RNN) of file key, the index-th file of cluster.
    full_images: full_image_dict of this cluster; when it has the model's image method, the panel
    shows the whole recording with the input boxed."""
    image_method = RNN_METHOD if model == "RNN" else method
    full_image = full_images.get(image_method, {}).get(key)
    if model == "RNN":
        return dict(frequency=pulse["freqs"], spectrum=pulse["inputs"][cluster][index][0],
                    window=pulse["bounds"][cluster][key], full_image=full_image, image_method=image_method)
    return dict(frequency=freq_dict[cluster][index, 0], spectrum=magnitude_dict[cluster][index, 0],
                full_image=full_image, image_method=image_method)


def plot_classification_regions(key, model, result_dict, entropy_dict, cluster_data, path, N, save = False,
                                frequency=None, spectrum=None, spectrum_ymax=None, window=None,
                                full_image=None, image_method=None):
    """Time series with the classified window shaded; window = (onset, end) sample indices of a
    variable-length pulse (RNN) instead of the N samples after the onset. If frequency / spectrum (the classified
    segment's transform: 1D FFT magnitude or 2D scalogram / mel image) are given, they are
    drawn in a second panel below. spectrum_ymax fixes the FFT y-axis to [0, spectrum_ymax]
    (e.g. the max over all files, so plots are comparable); default is this file's max."""
    if spectrum is None and full_image is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    else:
        fig, (ax, spec_ax) = plt.subplots(2, 1, figsize=(8, 8))
    df = cluster_data
    time_arr = df['Time (s)'].values
    amp_arr = df['Amplitude (V)'].values

    signal_line = ax.plot(time_arr, amp_arr, color='black', linewidth=0.8, alpha=0.7, label='AE Signal')

    color_map = {i: CLASS_COLORS.get(name.lower(), 'gray') for i, name in enumerate(OUTPUT_CLASS_NAMES)}
    label_map = {i: f'{name} ({i})' for i, name in enumerate(OUTPUT_CLASS_NAMES)}
    used_labels = set()
    
    if PULSE_DETECTION_BOOL:
        cls_id = int(result_dict[0])
        anchor = onset_anchor_index(amp_arr, time_arr)
        onset = onset_picker(amp_arr, time_arr)
        t_start = time_arr[onset]
        t_end = time_arr[onset + N - 1]
        if window is not None:
            t_start, t_end = time_arr[window[0]], time_arr[window[1] - 1]
            ax.axvline(t_end, color="red", linestyle="--", linewidth=1.2, label="Detected end (AIC)")
        ax.axvline(
            time_arr[anchor],
            color="orange",
            linestyle=":",
            linewidth=1.2,
            label=(
                "Envelope peak"
                if AIC_BOOL
                else "Time threshold"
            ),
        )
        ax.axvline(
            time_arr[onset],
            color="blue",
            linestyle="--",
            linewidth=1.2,
            label=(
                "Detected onset (AIC)"
                if AIC_BOOL
                else "Time threshold (onset)"
            ),
        )
    else:
        cls_id = int(result_dict[0])
        segment_start = np.flatnonzero(time_arr >= time_threshold)[0]
        t_start = time_arr[segment_start]
        t_end = time_arr[segment_start + N - 1]

    color = color_map.get(cls_id, 'gray')
    label = label_map.get(cls_id, f'Class {cls_id}') if cls_id not in used_labels else None

    ax.axvspan(t_start, t_end, color=color, alpha=0.25, edgecolor='none', label=label)
    used_labels.add(cls_id)
    legend_patches = [
        mpatches.Patch(color=color_map[i], alpha=0.25, label=label_map[i])
        for i in label_map
    ]
    # --contrast noise reference before the onset
    noise_s = None
    span = noise_span(onset) if PULSE_DETECTION_BOOL else None
    if span is not None:
        noise_s = (time_arr[span[0]], time_arr[span[1] - 1])
        ax.axvspan(*noise_s, color=NOISE_COLOR, alpha=0.2, edgecolor='none')
        legend_patches.append(mpatches.Patch(color=NOISE_COLOR, alpha=0.2,
                                             label=f"Noise reference ({args.pre_len} samples)"))
    handles = signal_line + [line for line in ax.get_lines()[1:] if line.get_label() == "Detected end (AIC)"] \
        + legend_patches
    # ax.set_xlim(0.0, 0.00005*6)
    ax.set_ylim(-0.08, 0.08)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude (V)', fontsize=12)
    if window is not None:
        title = f'{key} (Pulse = {window[1] - window[0]}, Entropy = {entropy_dict:.3f})'
    elif PULSE_DETECTION_BOOL:
        title = f'{key} (Window = {N}, Entropy = {entropy_dict:.3f})'
    else:
        title = (
            f'{key} (Window = {N}, Strid = {N}, '
            f'Entropy = {entropy_dict:.3f}'
        )
    ax.set_title(title, fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(handles=handles, loc='upper right')
    # ax.legend(loc='upper right')

    if full_image is not None:
        draw_full_image_panel(fig, spec_ax, full_image, (t_start, t_end), image_method, x_lim=ax.get_xlim(),
                              input_name="Pulse input (onset to AIC end)" if window is not None
                              else f"Model input ({N} samples)", noise_s=noise_s)
        fig.tight_layout()
    elif spectrum is not None:
        draw_spectrum_panel(fig, spec_ax, frequency, spectrum, color, time_arr[1] - time_arr[0],
                            spectrum_ymax,
                            pulse_duration_us=None if window is None
                            else (window[1] - window[0]) * (time_arr[1] - time_arr[0]) * 1e6)
        fig.tight_layout()

    if save:   
        path_dir = os.path.join(path, model, class_folder(cls_id))
        file_path = os.path.join(path_dir, key + ".png")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        plt.savefig(file_path)

    else:
        save_current_figure(f"classification_regions_{model}_{key}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Unlabeled-data post-processing: SNR gate and open-set rejection
# ---------------------------------------------------------------------------
SHAPE_BAND_KHZ = 50
SHAPE_FMAX_KHZ = 1000
SUMMARY_BANDS_KHZ = [(0, 100), (100, 300), (300, 600), (600, 1000)]


def segment_snr(dataframe, segment):
    """Peak |amplitude| of the onset segment / std of everything recorded before it (NaN if < 100
    pre-onset samples)."""
    pre = dataframe.loc[dataframe["Time (s)"] < segment["Time (s)"].iloc[0], "Amplitude (V)"].to_numpy()
    if len(pre) < 100:
        return np.nan
    return float(np.abs(segment["Amplitude (V)"].to_numpy()).max() / max(pre.std(), np.finfo(float).eps))


def band_power(segment, edges_khz):
    """Power of the onset segment in each [lo, hi) kHz band."""
    amplitude = segment["Amplitude (V)"].to_numpy(dtype=float)
    amplitude = amplitude - amplitude.mean()
    dt = np.diff(segment["Time (s)"].to_numpy()[:2])[0]
    power = np.abs(np.fft.rfft(amplitude)) ** 2
    freqs = np.fft.rfftfreq(len(amplitude), dt) / 1e3
    return np.array([power[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in edges_khz])


def spectral_shape(segment):
    """Log of the normalized band-power profile (0-1 MHz, 50 kHz bands): spectral shape only, so a
    change of sensor gain / source distance between datasets does not change it."""
    edges = np.arange(0, SHAPE_FMAX_KHZ + SHAPE_BAND_KHZ, SHAPE_BAND_KHZ)
    power = band_power(segment, list(zip(edges[:-1], edges[1:])))
    return np.log10(power / max(power.sum(), np.finfo(float).eps) + 1e-6)


def segments_of(signal_data, classes, func):
    """func(segment) for every file of the given classes, in the same order as X / y."""
    return [func(df_lst[0]) for c in classes for df_lst in signal_data[c].values()]


class OpenSetRejector:
    """Per-class kNN distance in standardized spectral-shape space. A sample is accepted for class c
    if its distance to the k-th nearest training sample of c is at most the given quantile of the
    leave-one-out k-th-neighbour distances among c's own training samples."""

    def __init__(self, k=5, quantile=0.95):
        self.k = k
        self.quantile = quantile

    def _kth_distance(self, Z, reference, leave_one_out=False):
        d = np.sqrt(((Z[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2))
        d.sort(axis=1)
        return d[:, self.k] if leave_one_out else d[:, self.k - 1]

    def fit(self, F, y):
        self.mean_ = F.mean(axis=0)
        self.std_ = F.std(axis=0) + 1e-9
        Z = (F - self.mean_) / self.std_
        self.reference_ = {c: Z[y == c] for c in np.unique(y)}
        self.threshold_ = {c: float(np.quantile(self._kth_distance(Zc, Zc, leave_one_out=True), self.quantile))
                           for c, Zc in self.reference_.items()}
        return self

    def accept(self, F, predicted):
        Z = (np.asarray(F) - self.mean_) / self.std_
        accepted = np.zeros(len(Z), dtype=bool)
        for c, reference in self.reference_.items():
            rows = np.flatnonzero(predicted == c)
            if len(rows):
                accepted[rows] = self._kth_distance(Z[rows], reference) <= self.threshold_[c]
        return accepted


def apply_snr_gate_and_rejection(result_dict, prob_dict, keys, snr, shapes, rejector):
    """Overwrite the per-file predictions of every model: high-SNR hits get their most probable
    non-Normal class, then hits far from their predicted class become UNKNOWN_ID."""
    normal_id = TRAIN_CLASSES.index("normal") if "normal" in TRAIN_CLASSES else None
    for m in result_dict:
        probs = np.array([prob_dict[m][k][0] for k in keys])
        predicted = probs.argmax(axis=1)
        if args.snr_gate is not None and normal_id is not None:
            gated = (snr >= args.snr_gate) & (predicted == normal_id)
            masked = probs.copy()
            masked[:, normal_id] = -np.inf
            predicted[gated] = masked[gated].argmax(axis=1)
            log(f"  {m}: SNR gate moved {int(gated.sum())} of {int((probs.argmax(axis=1) == normal_id).sum())} "
                f"Normal predictions to an abnormal class")
        if rejector is not None:
            accepted = rejector.accept(shapes, predicted)
            log(f"  {m}: open-set rejection marked {int((~accepted).sum())} of {len(keys)} files Unknown")
            predicted[~accepted] = UNKNOWN_ID
        for k, p in zip(keys, predicted):
            result_dict[m][k] = np.array([p])


# Accuracy of every model on dataset-test (labeled test split) and dataset-new (unlabeled data whose
# first sub-folder names a training class, e.g. "Gassing/<file>"); written by save_accuracy_tables
ACCURACY_ROWS = []
CONFUSION_ROWS = []
MODEL_DISPLAY_NAMES = {"XGB": "XGBoost"}


def record_accuracy(dataset, model, y_true, y_pred):
    """One accuracy row (overall, recall per true class, prediction count per class) and the
    confusion matrix of a model on a dataset. Predictions may include UNKNOWN_ID (counted as wrong)."""
    model = MODEL_DISPLAY_NAMES.get(model, model)
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    row = {"dataset": dataset, "model": model, "n": len(y_true),
           "accuracy": float((y_true == y_pred).mean()) if len(y_true) else np.nan}
    for class_id, name in enumerate(AR_CLASS_NAMES):
        is_class = y_true == class_id
        row[f"recall_{name}"] = float((y_pred[is_class] == class_id).mean()) if is_class.any() else np.nan
    for class_id, name in enumerate(OUTPUT_CLASS_NAMES):
        row[f"predicted_{name}"] = int((y_pred == class_id).sum())
    ACCURACY_ROWS.append(row)
    for true_id, true_name in enumerate(AR_CLASS_NAMES):
        for pred_id, pred_name in enumerate(OUTPUT_CLASS_NAMES):
            CONFUSION_ROWS.append({"dataset": dataset, "model": model, "true": true_name, "predicted": pred_name,
                                   "count": int(((y_true == true_id) & (y_pred == pred_id)).sum())})


def record_unlabeled_accuracy(result_dict, keys):
    """record_accuracy on dataset-new for the files whose first path part is a training class name
    (case-insensitive); the others have no label and are left out."""
    class_index = {name.lower(): i for i, name in enumerate(TRAIN_CLASSES)}
    labeled = [(k, class_index[k.split("/")[0].lower()]) for k in keys
               if "/" in k and k.split("/")[0].lower() in class_index]
    if not labeled:
        log("  dataset-new: no file sits in a folder named after a training class; no accuracy")
        return
    log(f"  dataset-new accuracy on {len(labeled)} of {len(keys)} files with a class folder")
    for m in result_dict:
        record_accuracy("dataset-new", m, [y for _, y in labeled], [int(result_dict[m][k][0]) for k, _ in labeled])


def save_accuracy_tables():
    """accuracy.csv (one row per dataset and model) and confusion_matrices.csv in the result folder."""
    if not ACCURACY_ROWS:
        return
    os.makedirs(FIGURE_DIR, exist_ok=True)
    table = pd.DataFrame(ACCURACY_ROWS)
    table.to_csv(os.path.join(FIGURE_DIR, "accuracy.csv"), index=False)
    pd.DataFrame(CONFUSION_ROWS).to_csv(os.path.join(FIGURE_DIR, "confusion_matrices.csv"), index=False)
    print("Accuracy (" + os.path.join(FIGURE_DIR, "accuracy.csv") + "):")
    print(table.to_string(index=False, float_format="%.3f"))


def save_prediction_summary(result_dict, keys, segments, snr, out_dir):
    """predictions.csv: one row per file and model. summary.csv: per model and predicted class, the
    file count and the mean share of onset-window power in each frequency band (a number for
    'where the energy of the predicted gassing / cracking hits sits')."""
    os.makedirs(out_dir, exist_ok=True)
    shares = np.array([band_power(s, SUMMARY_BANDS_KHZ) for s in segments])
    shares /= np.maximum(shares.sum(axis=1, keepdims=True), np.finfo(float).eps)
    band_names = [f"power_{lo}-{hi}kHz" for lo, hi in SUMMARY_BANDS_KHZ]

    rows, summary = [], []
    for m in result_dict:
        predicted = np.array([int(result_dict[m][k][0]) for k in keys])
        for k, p, s, share in zip(keys, predicted, snr, shares):
            rows.append({"model": m, "file": k, "predicted": OUTPUT_CLASS_NAMES[p], "snr": s,
                         **dict(zip(band_names, share))})
        for class_id, name in enumerate(OUTPUT_CLASS_NAMES):
            chosen = predicted == class_id
            summary.append({"model": m, "predicted": name, "n": int(chosen.sum()),
                            **dict(zip(band_names, shares[chosen].mean(axis=0) if chosen.any()
                                       else [np.nan] * len(band_names)))})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format="%.3f"))


def main():
    global time_threshold

    # -----------------------------------------------------------------------
    # Training of model
    # -----------------------------------------------------------------------
    log("[1/11] Loading labeled clusters")
    cluster_data = load_clusters(
        {c: cluster_folders[c] for c in TRAIN_CLASSES},
        active_learning_folders=ACTIVE_LEARNING_FOLDERS,
        exclude_active_learning=EXCLUDED_ACTIVE_LEARNING_CLASSES,
    )
    save_active_learning_manifest()
    log("[2/11] Splitting into noise / signal segments")
    signal_data = process_data(cluster_data, N, time_threshold)
    if NOISE_REFERENCE_INPUTS:
        drop_short_pretrigger(signal_data, cluster_data)

    if signal_data.get('normal'):
        log("[3/11] Plotting normal signal figures")
        plot_noise_moving_average(signal_data['normal'])
        plot_noise_signals(signal_data['normal'])
        plot_noise_mean_std(signal_data['normal'])

    log(f"[4/11] Running {method} transform on labeled data")
    keys_dict, freq_dict, magnitude_dict = transform_all(signal_data, method, cluster_data)
    log("  Plotting spectra")
    plot_spectra(freq_dict, magnitude_dict, method)

    p90_point = None
    if method in ('wavelet', 'chirp', 'spectrogram'):
        # spectrogram: ~8000 pixels (all FFT bins), so the feature-vector models use the P90 mask too
        log("  Computing P90 feature mask")
        p90_point = compute_p90_point(magnitude_dict)
        plot_p90_mask(p90_point, N)
    elif method == 'mel':
        # The mel image is small, so the feature-vector models use every pixel
        p90_point = np.ones(np.asarray(magnitude_dict['normal']).shape[2:], dtype=bool)
    # Model inputs; the figures keep the raw transform in magnitude_dict
    feature_dict = magnitude_dict
    if args.contrast:
        log(f"  --contrast: pulse minus the noise in [onset - {args.pre_guard + args.pre_len}, "
            f"onset - {args.pre_guard}) samples")
        feature_dict = contrast_features(magnitude_dict, signal_data, cluster_data, keys_dict, method)
        report_contrast(feature_dict, freq_dict, TRAIN_CLASSES, "contrast_by_class.png")
    elif args.wiener:
        log(f"  --wiener: noise power from [onset - {args.pre_guard + args.pre_len}, onset - {args.pre_guard}) "
            f"samples, gain floor {args.wiener_floor}")
        feature_dict = wiener_features(magnitude_dict, signal_data, cluster_data, keys_dict, method)
    magnitude_input_dict = select_features(feature_dict, method, p90_point)
    image_dict = cnn_images(feature_dict, method, in_db=args.contrast)

    log("[5/11] Building train/test split")
    confirmed_classes = TRAIN_CLASSES
    print("Confirmed classes:", confirmed_classes)
    X = np.vstack([magnitude_input_dict[key][:,0,:] for key in confirmed_classes])
    y = np.array([i for i, key in enumerate(confirmed_classes) for _ in range(len(magnitude_input_dict[key]))])

    sample_keys = [
        (class_id, file_key)
        for class_id, class_name in enumerate(confirmed_classes)
        for file_key in signal_data[class_name]
    ]
    if len(sample_keys) != len(y):
        raise ValueError("FFT samples and source-file keys are not aligned")

    sample_key_to_index = {key: index for index, key in enumerate(sample_keys)}
    sample_indices = np.arange(len(X))
    train_valid_idx, test_idx = train_test_split(
        sample_indices,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Train+Valid Train Valid
    train_idx, valid_idx = train_test_split(
        train_valid_idx,
        test_size=0.20,
        random_state=42,
        stratify=y[train_valid_idx],  # y of train_valid_idx
    )

    # --pca: fitted on the training split only, then applied to every feature vector (labeled clusters
    # here, the unlabeled data later); XGBoost / TabPFN / TabICL see the components
    feature_pca = None
    if args.pca:
        feature_pca = fit_feature_pca(X[train_idx])
        magnitude_input_dict = pca_features(magnitude_input_dict, feature_pca)
        X = np.vstack([magnitude_input_dict[key][:, 0, :] for key in confirmed_classes])

    # Final train, validation, and test splits.
    X_train, X_valid, X_test = X[train_idx], X[valid_idx], X[test_idx]
    y_train, y_valid, y_test = y[train_idx], y[valid_idx], y[test_idx]
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Validation set size: {X_valid.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    class_counts = np.bincount(y, minlength=len(confirmed_classes))
    print("Classes:", dict(enumerate(confirmed_classes)))
    print("Class counts:", dict(zip(confirmed_classes, class_counts)))
    print("Majority-class baseline:", class_counts.max() / len(y))
    train_file_keys = {sample_keys[index][1] for index in train_idx}
    test_file_keys = {sample_keys[index][1] for index in test_idx}
    print("Source files present in both splits:", len(train_file_keys & test_file_keys))

    # SNR of the training classes: shows which --snr-gate separates Normal from the abnormal hits
    if PULSE_DETECTION_BOOL:
        train_snr = np.array([
            segment_snr(cluster_data[c][file_key], df_lst[0])
            for c in confirmed_classes for file_key, df_lst in signal_data[c].items()
        ])
        for class_id, class_name in enumerate(AR_CLASS_NAMES):
            print(f"SNR {class_name}: percentiles 1/10/50/90/99 = "
                  f"{np.round(np.nanpercentile(train_snr[y == class_id], [1, 10, 50, 90, 99]), 2)}")

    rejector = None
    if args.reject_quantile is not None:
        shape_features = np.array(segments_of(signal_data, confirmed_classes, spectral_shape))
        rejector = OpenSetRejector(k=args.reject_k, quantile=args.reject_quantile).fit(
            shape_features[train_idx], y_train)
        # Labeled test files should be rejected at about 1 - quantile
        accepted = rejector.accept(shape_features[test_idx], y_test)
        for class_id, class_name in enumerate(AR_CLASS_NAMES):
            print(f"Open-set rejector: {class_name} threshold {rejector.threshold_[class_id]:.2f}, "
                  f"labeled test files accepted {accepted[y_test == class_id].mean():.3f}")

    # ARMA model
    log(f"[6/11] Training AR({AR_ORDER}) model")
    path_test = os.path.join(FIGURE_DIR, 'dataset-test') 
    ar_y_test, ar_log_likelihoods, test_sequences, test_filekeys, full_sequences = run_ar_model(
        signal_data, cluster_data, sample_key_to_index, train_idx, valid_idx, test_idx
    )
    # Classified-window spectra of the test files, in the same order as test_filekeys
    if [sample_keys[index][1] for index in test_idx] != list(test_filekeys):
        raise ValueError("Test spectra and test file keys are not aligned")
    test_spectrum_kwargs = dict(
        frequencies=np.vstack([np.asarray(freq_dict[key])[:, 0] for key in confirmed_classes])[test_idx],
        spectra=np.vstack([np.asarray(magnitude_dict[key])[:, 0] for key in confirmed_classes])[test_idx],
    )
    # Shared FFT y-axis: max over every test spectrum
    test_spectrum_kwargs["spectrum_ymax"] = float(np.nanmax(test_spectrum_kwargs["spectra"]))
    # Whole-recording images of the test files, with the N-sample model input boxed
    test_full_images = full_image_dict(dict(zip(test_filekeys, full_sequences)), args.rnn)
    if method in test_full_images:
        log(f"  Whole-recording {method} images of {len(test_filekeys)} test files")
        test_segments = [signal_data[confirmed_classes[sample_keys[i][0]]][sample_keys[i][1]][0] for i in test_idx]
        test_spectrum_kwargs.update(
            full_images=[test_full_images[method][k] for k in test_filekeys],
            windows=[(s["Time (s)"].iloc[0], s["Time (s)"].iloc[-1]) for s in test_segments],
            image_method=method,
        )
    save_figs('ARMA', ar_y_test, ar_log_likelihoods, full_sequences, test_filekeys, path_test,
              **test_spectrum_kwargs)

    # XGBoost
    log("[7/11] Training XGBoost")
    xgb_model = train_xgboost(X_train, y_train, X_valid, y_valid, X_test, y_test, confirmed_classes)
    save_figs('XGB', y_test, xgb_model.predict_proba(X_test), full_sequences, test_filekeys, path_test,
              **test_spectrum_kwargs)
    models = {"XGBoost": xgb_model}

    # TabPFN / TabICL (no early stopping, so the validation split is unused)
    for m in MODEL_LST[1:]:
        log(f"[8/11] Training {m}")
        try:
            models[m] = train_tabular(m, X_train, y_train, X_test, y_test, confirmed_classes)
        except Exception as e:  # e.g. TabPFN without TABPFN_TOKEN, or no internet for the weights
            log(f"  WARNING: skipping {m}: {type(e).__name__}: {e}")
            continue
        save_figs(m, y_test, models[m].predict_proba(X_test), full_sequences, test_filekeys, path_test,
                  **test_spectrum_kwargs)
    model_inputs = {m: magnitude_input_dict for m in models}

    # CNN on the full spectrum (1D, fft) or time-frequency image (2D, wavelet / mel / chirp)
    log(f"[9/11] Training {'2D' if method in IMAGE_METHODS else '1D'} CNN on {method} inputs")
    X_img = np.vstack([image_dict[key][:, 0] for key in confirmed_classes])
    print(f"CNN input shape: {X_img.shape[1:]}, kernel size: {args.cnn_kernel}, "
          f"scaling: {'per-sample min-max [0, 1]' if args.min_max_scale else 'train mean / std'}, "
          f"input range: [{X_img.min():.3g}, {X_img.max():.3g}]")
    os.makedirs(os.path.join(FIGURE_DIR, 'models'), exist_ok=True)
    cnn_model = train_cnn(X_img[train_idx], y_train, X_img[valid_idx], y_valid,
                          X_img[test_idx], y_test, confirmed_classes,
                          checkpoint_path=os.path.join(FIGURE_DIR, 'models', 'cnn_best.pt'))
    plot_cnn_training_history(cnn_model, os.path.join(FIGURE_DIR, 'models'))
    save_figs('CNN', y_test, cnn_model.predict_proba(X_img[test_idx]), full_sequences, test_filekeys, path_test,
              **test_spectrum_kwargs)
    models["CNN"] = cnn_model
    model_inputs["CNN"] = image_dict

    # RNN on the --method image from the onset to the AIC pulse end (variable length)
    pulse = None
    pulse_threshold = None
    if args.rnn:
        log(f"[9/11] Detecting pulse ends (AIC) and training RNN on the {RNN_METHOD} pulse images")
        if args.pulse_ratio_quantile is not None:
            normal_id = confirmed_classes.index("normal")
            pulse_threshold = pulse_ratio_threshold(
                signal_data, cluster_data, [sample_keys[i][1] for i in train_idx if sample_keys[i][0] == normal_id])
        pulse = pulse_scalograms(signal_data, cluster_data, keys_dict, pulse_threshold)
        save_pulse_bounds(pulse, cluster_data, os.path.join(FIGURE_DIR, 'pulse_bounds'))
        X_rnn = [x[0] for key in confirmed_classes for x in pulse["model"][key]]
        rnn_model = train_rnn([X_rnn[i] for i in train_idx], y_train, [X_rnn[i] for i in valid_idx], y_valid,
                              [X_rnn[i] for i in test_idx], y_test, confirmed_classes,
                              checkpoint_path=os.path.join(FIGURE_DIR, 'models', 'rnn_best.pt'))
        plot_cnn_training_history(rnn_model, os.path.join(FIGURE_DIR, 'models'), name="RNN")
        rnn_figure_kwargs = dict(test_spectrum_kwargs)
        if RNN_METHOD in test_full_images:
            # Box the onset-to-end pulse instead of the N-sample window
            bounds = [pulse["bounds"][confirmed_classes[sample_keys[i][0]]][sample_keys[i][1]] for i in test_idx]
            rnn_figure_kwargs.update(
                full_images=[test_full_images[RNN_METHOD][k] for k in test_filekeys],
                windows=[(seq["Time (s)"].iloc[onset], seq["Time (s)"].iloc[end - 1])
                         for seq, (onset, end) in zip(full_sequences, bounds)],
                image_method=RNN_METHOD,
            )
        save_figs('RNN', y_test, rnn_model.predict_proba([X_rnn[i] for i in test_idx]), full_sequences,
                  test_filekeys, path_test, **rnn_figure_kwargs)
        models["RNN"] = rnn_model
        model_inputs["RNN"] = pulse["model"]

    if feature_pca is not None:
        log("[10/11] SHAP analysis skipped: with --pca the features are components, not time-frequency bins")
    else:
        log(f"[10/11] SHAP analysis for {', '.join(SHAP_MODEL_LST)} on {method} features (test set)")
    frequency = np.asarray(freq_dict[confirmed_classes[0]])[:, 0, :].mean(axis=0)
    time_us = None
    if p90_point is not None:
        first_segment = next(iter(signal_data[confirmed_classes[0]].values()))[0]
        dt = np.diff(first_segment["Time (s)"].to_numpy()[:2])[0]
        if method in STFT_METHODS:
            # Frame centers
            time_us = mel_frame_centers(p90_point.shape[1]) * dt * 1e6
        else:
            time_us = np.arange(p90_point.shape[1]) * dt * 1e6
    for m in SHAP_MODEL_LST if feature_pca is None else []:
        log(f"  {m}")
        run_shap_analysis(models[m], m, X_test, y_test, confirmed_classes, p90_point, frequency,
                          os.path.join(FIGURE_DIR, 'shap', f"{m}_{method}"), background=X_train,
                          time_us=time_us)
    path_model = os.path.join(FIGURE_DIR, 'models', 'data.pkl') 
    os.makedirs(os.path.dirname(path_model), exist_ok=True)
    pickle.dump(models, open(path_model, 'wb'))
    save_accuracy_tables()  # dataset-test now; rewritten with dataset-new at the end

    test_cnn_dir = os.path.join(path_test, "CNN")
    if any(Path(test_cnn_dir).rglob("*.png")):
        create_gallery(
            test_cnn_dir,
            selected_names=None,
            output_path=os.path.join(path_test, "index.html"),
            title="Dataset-test CNN misclassifications",
            dataset_test=True,
            dataset_test_model="CNN",
            csv_filename="dataset_test_labels.csv",
        )
    else:
        log("No dataset-test CNN PNGs to include in an HTML gallery")

    # Labeled clusters that were not training classes
    if not HELD_OUT_CLASSES:
        log("[11/11] All labeled clusters are training classes; nothing held out to classify")
    for cluster in HELD_OUT_CLASSES:
        log(f"[11/11] Classifying held-out '{cluster}' cluster")
        result_dict, prob_dict, entropy_dict = classify_segments(models, model_inputs, keys_dict, cluster)
        path_held_out = os.path.join(FIGURE_DIR, cluster)
        plot_spectra_by_predicted_class(freq_dict, magnitude_dict, keys_dict, result_dict, cluster,
                                        method, os.path.join(path_held_out, 'class_spectra'))
        held_out_keys = keys_dict[cluster] if PULSE_DETECTION_BOOL else [keys_dict[cluster][9]]
        held_out_images = full_image_dict({k: cluster_data[cluster][k] for k in held_out_keys}, "RNN" in models)
        file_index = {k: i for i, k in enumerate(keys_dict[cluster])}
        # Shared FFT y-axis: max over every spectrum in this cluster
        spectrum_ymax = float(np.nanmax(magnitude_dict[cluster][:, 0]))
        for k in held_out_keys:
            for m in models:
                plot_classification_regions(
                    k,
                    m,
                    result_dict[m][k],
                    entropy_dict[m][k],
                    cluster_data[cluster][k],
                    path_held_out,
                    N,
                    save=True,
                    spectrum_ymax=spectrum_ymax,
                    **region_spectrum_kwargs(m, cluster, k, file_index[k], freq_dict, magnitude_dict, pulse,
                                             held_out_images),
                )

    # -----------------------------------------------------------------------
    # Unlabeled test data
    # -----------------------------------------------------------------------
    # Unlabeled recordings start before the trigger (t < 0) and the pulse can sit just before t = 0:
    # with AIC, the envelope peak is searched over the whole recording; otherwise from t = 0.
    time_threshold = -np.inf if AIC_BOOL else 0
    log("[Unlabeled 1/4] Loading unlabeled test data")
    # Only the subfolders of the training classes, e.g. Normal / Gassing / Cracking for a 3-class model
    cluster_data = load_clusters(unlabeled_folders, max_files=args.unlabel, subfolders=TRAIN_CLASSES)
    signal_data = process_unlabeled_data(cluster_data, N)
    if NOISE_REFERENCE_INPUTS:
        drop_short_pretrigger(signal_data, cluster_data)

    log(f"[Unlabeled 2/4] Running {method} transform")
    keys_dict, freq_dict, magnitude_dict = transform_all(signal_data, method, cluster_data)
    feature_dict = magnitude_dict
    if args.contrast:
        feature_dict = contrast_features(magnitude_dict, signal_data, cluster_data, keys_dict, method)
        report_contrast(feature_dict, freq_dict, list(keys_dict), "contrast_unlabeled.png")
    elif args.wiener:
        feature_dict = wiener_features(magnitude_dict, signal_data, cluster_data, keys_dict, method)
    magnitude_input_dict = select_features(feature_dict, method, p90_point)
    if feature_pca is not None:
        magnitude_input_dict = pca_features(magnitude_input_dict, feature_pca)
    model_inputs = {m: magnitude_input_dict for m in models if m not in ("CNN", "RNN")}
    if "CNN" in models:
        model_inputs["CNN"] = cnn_images(feature_dict, method, in_db=args.contrast)
    if "RNN" in models:
        pulse = pulse_scalograms(signal_data, cluster_data, keys_dict, pulse_threshold)
        save_pulse_bounds(
            pulse,
            cluster_data,
            os.path.join(FIGURE_DIR, 'dataset-new', 'pulse_bounds'),
            save_plots=not args.skip_new_data_pngs,
        )
        model_inputs["RNN"] = pulse["model"]

    log("[Unlabeled 3/4] Classifying segments")
    result_dict, prob_dict, entropy_dict = classify_segments(models, model_inputs, keys_dict, 'test')

    test_segments = [signal_data['test'][k][0] for k in keys_dict['test']]
    test_snr = np.array([segment_snr(cluster_data['test'][k], s) for k, s in zip(keys_dict['test'], test_segments)])
    print(f"SNR unlabeled: percentiles 1/10/50/90/99 = "
          f"{np.round(np.nanpercentile(test_snr, [1, 10, 50, 90, 99]), 2)}")
    if args.snr_gate is not None or rejector is not None:
        apply_snr_gate_and_rejection(result_dict, prob_dict, keys_dict['test'], test_snr,
                                     np.array([spectral_shape(s) for s in test_segments]), rejector)

    path_drift = os.path.join(FIGURE_DIR, 'dataset-new')
    save_prediction_summary(result_dict, keys_dict['test'], test_segments, test_snr, path_drift)
    record_unlabeled_accuracy(result_dict, keys_dict['test'])
    save_accuracy_tables()
    if args.skip_new_data_pngs:
        log("  Skipping dataset-new class-spectrum PNGs")
    else:
        log(f"  Plotting {method} spectra by predicted class")
        plot_spectra_by_predicted_class(freq_dict, magnitude_dict, keys_dict, result_dict, 'test',
                                        method, os.path.join(path_drift, 'class_spectra'),
                                        class_names=OUTPUT_CLASS_NAMES)

    test_keys = keys_dict['test']
    entropy_m_k_dict = {
        m: {k.split('/')[-1]: entropy_dict[m][k] for k in test_keys}
        for m in models
    }
    top_20_names_by_model = {
        m: sorted(entropy_m_k_dict[m], key=entropy_m_k_dict[m].get, reverse=True)[:20]
        for m in models
    }
    cnn_top_names = top_20_names_by_model.get("CNN", [])
    cnn_top_name_set = set(cnn_top_names)
    cnn_top_test_keys = [k for k in test_keys if k.split('/')[-1] in cnn_top_name_set]

    # Shared FFT y-axis: max over every unlabeled spectrum in use
    spectrum_ymax = float(np.nanmax(magnitude_dict['test'][:, 0]))
    if method == 'fft':
        log(f"  FFT spectrum y-axis: [0, {spectrum_ymax:.4g}] V (max over {len(test_keys)} unlabeled files)")
    image_keys = cnn_top_test_keys if args.skip_new_data_pngs else test_keys
    if args.plot_full_image and (method in IMAGE_METHODS or "RNN" in models):
        log(f"  Whole-recording images for {len(image_keys)} unlabeled files")
    unlabeled_images = full_image_dict(
        {k: cluster_data["test"][k] for k in image_keys},
        "RNN" in models and not args.skip_new_data_pngs,
    )
    if args.skip_new_data_pngs:
        log(f"[Unlabeled 4/4] Saving {len(cnn_top_test_keys)} ambiguous CNN plots outside dataset-new")
    else:
        log(f"[Unlabeled 4/4] Saving classification plots for {len(test_keys)} files")
    cnn_image_root = (
        os.path.join(FIGURE_DIR, "ambiguous_CNN_images")
        if args.skip_new_data_pngs else path_drift
    )
    for idx, k in enumerate(test_keys, 1):
        if not args.skip_new_data_pngs and (idx % 50 == 0 or idx == len(test_keys)):
            log(f"  {idx}/{len(test_keys)} files plotted")
        for m in models:         
            if args.skip_new_data_pngs and (
                m != "CNN" or k.split('/')[-1] not in cnn_top_name_set
            ):
                continue
            plot_root = cnn_image_root if args.skip_new_data_pngs else path_drift
            plot_classification_regions(k, m, result_dict[m][k], entropy_dict[m][k],
                                        cluster_data["test"][k], plot_root, N, save=True,
                                        spectrum_ymax=spectrum_ymax,
                                        **region_spectrum_kwargs(m, 'test', k, idx - 1, freq_dict,
                                                                 magnitude_dict, pulse, unlabeled_images))
    for m in models:         
        top_20_names = top_20_names_by_model[m]
        print(m,':', top_20_names)
        if m == "CNN":
            create_gallery(
                os.path.join(cnn_image_root, "CNN"),
                top_20_names,
                os.path.join(FIGURE_DIR, "ambiguous_CNN.html"),
            )

if __name__ == "__main__":
    main()
    log("Done")
