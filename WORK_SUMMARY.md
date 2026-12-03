# Work summary

## VS Code file search

- Added a workspace `search.exclude` rule for `Old_data`, so its files are omitted from search and Ctrl+P without hiding the folder in Explorer.
- Kept `.vscode/settings.json` trackable despite the existing `.vscode` ignore rule.

## Active-learning training

- Updated `main.py` to load active-learning CSVs from `Data/Training/active_learning/Cluster_n (class_name)` into the corresponding training class.
- Centralized active-learning samples are included by default. The `--exclude-active-learning CLASS` option omits those samples for a selected class.
- Updated `main.sh` to retain the three active-learning configurations and add two all-training runs. All eight experiments use the matched test sets in `Data/261103` and `Data/261117`.
- The all-training runs use the existing chirp/AIC/RNN configuration, five classes, balanced sample weights, `N=1000`, and include all centralized active-learning samples.
- Validated Python and shell syntax, all three exclusion settings against the actual training directories, and the SLURM array with a dry run.
- Restored lexicographic ordering after merging centralized active-learning files. The split uses file indices, so appending moved files at the end would otherwise change the train/validation/test assignment under the same seed. Verified sorted keys and class counts for full training and all three exclusion settings.

## Matched test sets

- Reconstructed `Data/261103` with 480 CSVs and `Data/261117` with 526 CSVs, copying only files with the same relative paths and class labels in the baseline and active-normal prediction records. The original source folders were left untouched.
- Created `Data/261103_manifest.csv` and `Data/261117_manifest.csv` with each file's relative path, true label, and SHA-256 checksum. Verified the copied files against these manifests.
- Compared existing run predictions on the unchanged-path intersections. CNN accuracy was 93.3% to 83.1% for 261103 and 92.6% to 81.7% for 261117 (baseline to active-normal). This reduces path/label differences but is not a controlled retraining comparison.
- On the same 480-file 261103 intersection, CNN accuracy across baseline, active-220kHz, active-gassing, and active-normal was 93.3%, 77.1%, 70.0%, and 83.1%, respectively.

## Current training job

- Submitted SLURM job array `8152463_[6-7]` for the two all-training runs.
- At the last status check, both tasks were pending in the queue. They will use the corrected sorted training-file order; training results are not available yet.
