# Plain Python version exported from 02_deep_learning.ipynb
# Original code cells are kept unchanged; notebook text and declaration text are excluded.

# 0. Settings and toolkit
import os, re, glob, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, medfilt
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
warnings.filterwarnings("ignore")

# ============ SETTINGS: change these ============
GROUP_DIR   = "group_data"
UCI_ROOT    = None            # None = auto-find the folder that holds "Inertial Signals"
FS, WIN, STEP = 50, 128, 64   # sampling rate, window length (2.56 s), step (50% overlap)
TRIM_S      = 3               # seconds trimmed from both ends of each recording
EPOCHS      = 15
SEED        = 42
# ================================================

random.seed(SEED); np.random.seed(SEED)
os.makedirs("figures_dl", exist_ok=True)
ACT = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "laying"}
ACT_ID = {v: k for k, v in ACT.items()}
ALIAS = {"lying": "laying", "walk": "walking", "sit": "sitting", "stand": "standing", "walikng": "walking"}

# 1. Public dataset (UCI HAR, raw signals)
def find_uci_root():
    for base in [".", "/content", os.path.expanduser("~/.cache/kagglehub"), "/kaggle"]:
        for dp, _, fn in os.walk(base):
            if os.path.basename(dp) == "Inertial Signals" and "total_acc_x_train.txt" in fn:
                return os.path.dirname(os.path.dirname(dp))

root = UCI_ROOT or find_uci_root()
assert root, "UCI folder with 'Inertial Signals' not found. Upload it to Colab (or set UCI_ROOT)."
print("UCI folder:", root)

def read_uci(split):
    axes = [np.loadtxt(f"{root}/{split}/Inertial Signals/total_acc_{a}_{split}.txt") for a in "xyz"]
    return np.stack(axes, -1).astype(np.float32), np.loadtxt(f"{root}/{split}/y_{split}.txt").astype(int)

U_tr, uy_tr = read_uci("train")
U_te, uy_te = read_uci("test")
print("train", U_tr.shape, "| test", U_te.shape, "| NaNs:", int(np.isnan(U_tr).sum() + np.isnan(U_te).sum()))
print("train windows per activity:", {ACT[k]: int(v) for k, v in zip(*np.unique(uy_tr, return_counts=True))})

# 2. Our recordings: load and clean
def read_csv_axes(path):
    df = pd.read_csv(path)
    low = {c: c.lower() for c in df.columns}
    tcol = (next((c for c in df.columns if "seconds_elapsed" in low[c]), None)
            or next((c for c in df.columns if "time" in low[c]), None))
    axcols = [next((c for c in df.columns if re.search(rf"\b{a}\b", low[c]) and c != tcol), None) for a in "xyz"]
    if tcol is None or None in axcols:
        raise ValueError(f"{os.path.basename(path)}: no time/x/y/z columns found. Columns: {list(df.columns)}")
    d = df[[tcol] + axcols].apply(pd.to_numeric, errors="coerce").dropna()
    if d.empty:
        raise ValueError(f"{os.path.basename(path)}: no valid numeric sensor data found.")
    t = d[tcol].values.astype(float)
    return (t / 1e9 if t.max() > 1e8 else t), d[axcols].values.astype(float)

def clean_signal(t, a):
    o = np.argsort(t); t, a = t[o], a[o]
    ok = np.append(True, np.diff(t) > 0)
    dup = int((~ok).sum()); t, a = t[ok], a[ok]
    if len(t) < 2:
        return None, dup
    t = t - t[0]
    if np.median(np.linalg.norm(a, axis=1)) > 3:          # m/s^2 -> g
        a = a / 9.81
    grid = np.arange(TRIM_S, t[-1] - TRIM_S, 1 / FS)
    if len(grid) < WIN:
        return None, dup
    s = np.column_stack([np.interp(grid, t, a[:, i]) for i in range(3)])
    s = np.column_stack([medfilt(s[:, i], 3) for i in range(3)])
    b, a_ = butter(3, 20, fs=FS)
    return filtfilt(b, a_, s, axis=0), dup

G, gy, gp, grec = [], [], [], []
dups = 0
for ri, path in enumerate(sorted(glob.glob(f"{GROUP_DIR}/**/*.csv", recursive=True))):
    name = os.path.splitext(os.path.basename(path))[0].lower()
    if "meta" in name:
        continue
    if name == "raw data":
        name = os.path.basename(os.path.dirname(path)).lower()
    else:
        name = name.replace("_-_raw_data", "")
    if "_" not in name:
        print("skipped (use person_activity format):", name); continue
    person, act = name.split("_", 1); act = ALIAS.get(act, act)
    if act not in ACT_ID:
        print("skipped (unknown activity):", name); continue
    try:
        s, d = clean_signal(*read_csv_axes(path)); dups += d
    except Exception as e:
        print("skipped (CSV error):", path, e); continue
    if s is None:
        print("skipped (too short):", name); continue
    w = np.stack([s[i:i + WIN] for i in range(0, len(s) - WIN + 1, STEP)])
    G.append(w); gy += [ACT_ID[act]] * len(w); gp += [person] * len(w); grec += [ri] * len(w)

if not G:
    raise FileNotFoundError(f"No valid recording CSV files found in {GROUP_DIR}. Check the folder names and CSV locations.")

G = np.concatenate(G).astype(np.float32); gy = np.array(gy); gp = np.array(gp); grec = np.array(grec)
people = sorted(set(gp))
print("duplicate timestamps removed:", dups, "| windows:", G.shape, "| people:", people)
print(pd.crosstab(pd.Series(gp, name="person"), pd.Series([ACT[i] for i in gy], name="activity")))

# 3. Match activities between the two datasets
ACTS = sorted(set(gy.tolist())); NAMES = [ACT[i] for i in ACTS]
print("activities used:", NAMES)
keep = lambda X, y: (X[np.isin(y, ACTS)], y[np.isin(y, ACTS)])
U_tr, uy_tr = keep(U_tr, uy_tr); U_te, uy_te = keep(U_te, uy_te)
U_all, uy_all = np.concatenate([U_tr, U_te]), np.concatenate([uy_tr, uy_te])

# 4. The two networks (CNN and GRU) on the raw windows
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
tf.keras.utils.set_random_seed(SEED)
curves, preds, results = {}, {}, []

def net(kind, n):
    m = models.Sequential([layers.Input((WIN, 3))])
    if kind == "CNN":
        for f in (32, 64):
            m.add(layers.Conv1D(f, 7, padding="same", activation="relu")); m.add(layers.MaxPooling1D(2))
        m.add(layers.GlobalAveragePooling1D()); m.add(layers.Dropout(0.3))
    else:
        m.add(layers.GRU(48, return_sequences=True)); m.add(layers.GRU(24)); m.add(layers.Dropout(0.3))
    m.add(layers.Dense(n, activation="softmax"))
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def deep_fit_predict(kind, Xtr, ytr, Xte, tag):
    idx = {c: i for i, c in enumerate(ACTS)}
    yi = np.array([idx[c] for c in ytr])
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6
    order = np.random.RandomState(SEED).permutation(len(Xtr))
    m = net(kind, len(ACTS))
    h = m.fit(((Xtr - mu) / sd)[order], yi[order], epochs=EPOCHS, batch_size=64, validation_split=0.1,
              verbose=0, callbacks=[callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    curves[f"{tag} | {kind}"] = (h.history["loss"], h.history["val_loss"])
    return np.array(ACTS)[m.predict((Xte - mu) / sd, verbose=0).argmax(1)]

def run(study, Xtr, ytr, Xte, yte, test_on):
    for kind in ("CNN", "GRU"):
        p = deep_fit_predict(kind, Xtr, ytr, Xte, study)
        results.append(dict(study=study, model=kind, accuracy=accuracy_score(yte, p), macro_F1=f1_score(yte, p, average="macro")))
        preds[(study, kind)] = (yte, p)
    print(study, "done")

# 5. Study 0: public to public (sanity check)
run("S0 public to public", U_tr, uy_tr, U_te, uy_te, "UCI test people")
D = pd.DataFrame(results)
print(D.round(3)[["study", "model", "accuracy", "macro_F1"]].to_string(index=False))

# 6. Study 1: does it travel? (public to our recordings)
run("S1 public to ours", U_all, uy_all, G, gy, "our recordings")
D = pd.DataFrame(results)
print(D[D.study == "S1 public to ours"].round(3)[["study", "model", "accuracy", "macro_F1"]].to_string(index=False))

# 7. Compare with the classical models (notebook 1)
D = pd.DataFrame(results); D.to_csv("results_deep.csv", index=False)
if os.path.exists("results_all.csv"):
    ml = pd.read_csv("results_all.csv"); ml = ml[ml.features != "raw windows"]
    best = ml.loc[ml.groupby("study").accuracy.idxmax()]
    best = best.assign(model=best.model + " (" + best.features + ")")[["study", "model", "accuracy", "macro_F1"]]
    both = pd.concat([best.assign(family="best classical"), D[["study", "model", "accuracy", "macro_F1"]].assign(family="deep")])
    print(both.pivot_table(index="family", columns="study", values="accuracy", aggfunc="max").round(3).to_string())
    print(both.round(3).sort_values(["study", "family"]).to_string(index=False))
else:
    print("results_all.csv not found: run 01_machine_learning.ipynb first (same folder) for the comparison.")

# 8. Charts and evidence for the slides
t = D.pivot_table(index="model", columns="study", values="accuracy")
ax = t.plot(kind="bar", figsize=(6, 4)); ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy"); ax.set_title("Deep learning: public vs our recordings")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("figures_dl/deep_accuracy.png", dpi=200); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, kind in zip(axs, ("CNN", "GRU")):
    y, p = preds[("S1 public to ours", kind)]
    ConfusionMatrixDisplay.from_predictions(y, p, labels=ACTS, display_labels=NAMES, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"S1 {kind} on our recordings")
plt.tight_layout(); plt.savefig("figures_dl/cm_S1_deep.png", dpi=200); plt.close()

keys = [k for k in curves if k.startswith("S0")]
fig, axs = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.6), squeeze=False)
for ax, k in zip(axs[0], keys):
    ax.plot(curves[k][0], label="training loss"); ax.plot(curves[k][1], label="validation loss")
    ax.set_title(k); ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.savefig("figures_dl/training_curves.png", dpi=200); plt.close()
print("Saved: results_deep.csv, figures_dl/")