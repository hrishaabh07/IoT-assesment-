# Can public data recognise what we do? Activity recognition from phone motion data

**Module:** CYS6002-20 Securing the Internet of Things
**Assessment:** S1 IoT Portfolio
**Group:** 28

## 1. What this project does

We train machine-learning and deep-learning models on a **public** smartphone dataset (UCI HAR, phone on the waist) and test them on **our own** recordings (phone in a trouser pocket). We ask three questions:

1. Does a model trained on public data still work on our phones? (Studies 0 and 1)
2. How much of one person's own data does it take to tune a model to that person? (Study 2)
3. Can "anonymous" motion data tell the people in our group apart? (Study 3)

## 2. What is included

| Item | Description |
|---|---|
| `full_assessment_kaggle.ipynb` | The complete code: preprocessing, classical ML and deep learning, in one notebook |
| `group_data/` | Our dataset: 12 CSV recordings (m1, m2, m3 x laying, sitting, upstairs, walking) |
| `README.md` | This file |
| Presentation slides | Submitted separately through Turnitin |

**Public dataset (not included, link only):** UCI Human Activity Recognition Using Smartphones
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
The notebook needs the extracted folder that contains `train/Inertial Signals/` and `test/Inertial Signals/`.

**Our dataset on Kaggle / Drive:** [ADD LINK]
**Code repository:** [ADD LINK]

## 3. Our dataset

- **People:** 3 group members, anonymous codes `m1`, `m2`, `m3`
- **App:** phyphox, acceleration including gravity, exported as CSV (`Raw Data.csv`)
- **Phone:** iPhone 16 Pro Max, in the trouser pocket
- **Sampling:** 100 Hz (99.9 Hz measured), resampled to 50 Hz to match UCI HAR
- **Length:** 120 s per recording (150 s for sitting), with a 5 s start delay
- **Recorded on:** 14 December 2026
- **Activities:** walking, going upstairs, sitting, laying (12 recordings in total)
- **Collected:** acceleration only. No location, audio or camera data
- **Consent:** all three members agreed to the use of their data for this module

File names follow `person_activity.csv` (for example `m1_walking.csv`). Folders in the form `m1 walking/Raw Data.csv` are also accepted.

## 4. How to run it

### Option A: Kaggle (recommended, TensorFlow is already installed)

1. Create a new Kaggle notebook and import `full_assessment_kaggle.ipynb` (File > Import Notebook).
2. Click **Add Input** and attach **both** datasets:
   - our group dataset (the 12 recordings)
   - the UCI HAR dataset (the folder containing `Inertial Signals`)
3. Choose **Run All** (or run every cell from top to bottom, in one session).
4. Results appear in `/kaggle/working` (the **Output** panel).

### Option B: Colab or a local machine

1. Python 3.9 to 3.12 and these packages:
   `pip install numpy pandas scipy scikit-learn matplotlib tensorflow ipython`
2. Put our `group_data/` folder next to the notebook and unzip UCI HAR into the same folder.
3. In the "Settings" cell set `GROUP_DIR = "group_data"` and `UCI_ROOT = None` (the notebook searches for the UCI folder itself). If it is not found, set `UCI_ROOT` to the folder that contains `train` and `test`.
4. Run all cells from top to bottom.

All random seeds are fixed (`SEED = 42`). Results can still vary by a few thousandths between machines and library versions.

## 5. What the notebook does

**Part 1 (Member 1): preprocessing**
- Checks timestamps (no duplicates, blank rows or missing values were found in our files)
- Converts m/s^2 to g, trims 3 s from each end, resamples to 50 Hz
- Median filter (3 samples) and a 20 Hz low-pass Butterworth filter
- Cuts into 2.56 s windows (128 samples, 50% overlap): **1,125 windows** from our data
- Keeps the 4 activities that exist in both datasets
- Axes are deliberately **not** aligned to UCI, so that Study 1 measures the effect of phone placement

**Part 2 (Member 2): classical machine learning**
- Three descriptions of each window: raw axes, magnitude only, motion only (gravity removed)
- Models: Logistic Regression, Extra Trees (300 trees), Gradient Boosting (histogram, 150 iterations)
- Study 0: public to public (sanity check)
- Study 1: train on all UCI, test on our recordings
- Study 2: add 0 to 20 windows per activity from one person, test on the rest of that person
- Study 3: tell people apart from the same activity (chance = 0.33)

**Part 3 (Member 3): deep learning**
- 1D CNN (two Conv1D blocks, global average pooling) and a 2-layer GRU on raw windows
- Studies 0 and 1, then a comparison with the classical models

## 6. Output files

| File | Content |
|---|---|
| `prepared_data.npz` | Cleaned windows from both datasets (used by parts 2 and 3) |
| `results_all.csv` | Accuracy and macro-F1 for every classical model and study |
| `results_deep.csv` | Accuracy and macro-F1 for the CNN and GRU |
| `study2_calibration.csv` | Study 2 accuracy per person and calibration level |
| `study3_reidentification.csv` | Study 3 accuracy per activity |
| `gravity_by_activity.csv` | Average acceleration per axis, UCI (waist) vs ours (pocket) |
| `figures/`, `figures_dl/` | Charts and confusion matrices used in the slides |
| `results_package.zip` | The `figures` folder, zipped |

## 7. Main results

| Study | Result |
|---|---|
| 0. Public to public | up to 0.94 (GRU); best classical 0.90 |
| 1. Public to ours | 0.59 (Extra Trees, motion only); CNN and GRU about 0.31 |
| 2. Calibration | 0.585 with no own data, 0.741 with 20 windows per activity |
| 3. Re-identification | up to 1.00 (laying, raw axes) against 0.33 chance |

Exact values are in the CSV files produced by your run and may differ from these by about 0.002.

## 8. Troubleshooting

- **"0 recording files found" / AssertionError:** no dataset is attached. In Kaggle, click **Add Input** and attach the group dataset. The notebook ignores any file path containing the words `member`, `individual`, `public`, `uci` or `sample_data`, so do not use those words in the group dataset's name or folder.
- **"UCI folder with 'Inertial Signals' not found":** attach the UCI HAR dataset, or set `UCI_ROOT` in the Settings cell.
- **`No module named 'tensorflow'`:** run on Kaggle or Colab, or `pip install tensorflow` (Python 3.9 to 3.12). Parts 1 and 2 run without TensorFlow.
- **Parts 2 and 3 fail with a missing `prepared_data.npz` or `results_all.csv`:** run the parts in order, in the same session and folder.

## 9. Ethics and privacy

Only acceleration was recorded, using anonymous codes. All three members consented, and the data is used only for this module. Study 3 shows that even anonymous motion data can be used to tell people apart, which is discussed in the presentation.

## 10. AI use

The use of an AI tool is declared on the final slide of the presentation.
