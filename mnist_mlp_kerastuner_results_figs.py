import os
import json
import time
import random
import numpy as np

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    import keras_tuner as kt
except Exception:
    try:
        import kerastuner as kt
    except Exception as e2:
        raise RuntimeError("Install keras-tuner") from e2

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

ART_DIR = os.environ.get("KT_ART_DIR", "artifacts")      
FIG_DIR = os.environ.get("KT_FIG_DIR", "figures")       
MAX_TRIALS = int(os.environ.get("KT_MAX_TRIALS", "16"))  
EXECUTIONS_PER_TRIAL = int(os.environ.get("KT_EXEC_PER_TRIAL", "1"))
KEEP_TOP = int(os.environ.get("KT_KEEP_TOP", "3"))     
USE_MP = os.environ.get("KT_MIXED_PRECISION", "0") == "1"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

if USE_MP:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
        print("[Info] Mixed precision enabled (mixed_float16).")
    except Exception as e:
        print("[Warn] Could not enable mixed precision:", e)

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0
x_train = x_train.reshape((-1, 28 * 28))
x_test  = x_test.reshape((-1, 28 * 28))

x_train, x_val = x_train[:-10000], x_train[-10000:]
y_train, y_val = y_train[:-10000], y_train[-10000:]

num_classes = 10
input_dim = 28 * 28

def build_mlp(hp: kt.HyperParameters) -> keras.Model:
    model = keras.Sequential(name="mnist_mlp")

    use_batchnorm = hp.Boolean("use_batchnorm", default=True)

    model.add(layers.Input(shape=(input_dim,), name="input"))
    if use_batchnorm:
        model.add(layers.BatchNormalization(name="bn_input"))

    n_hidden = hp.Int("n_hidden", min_value=2, max_value=5, step=1)
    for i in range(n_hidden):
        units = hp.Int(f"units_{i+1}", min_value=64, max_value=448, step=64)
        model.add(layers.Dense(units, kernel_initializer="he_normal", name=f"dense_{i+1}"))

        act = hp.Choice(f"activation_{i+1}", values=["relu", "gelu"], default="relu")
        if act == "relu":
            model.add(layers.Activation("relu", name=f"act_{i+1}"))
        else:
            try:
                model.add(layers.Activation(tf.keras.activations.gelu, name=f"act_{i+1}"))
            except Exception:
                model.add(layers.Activation("relu", name=f"act_{i+1}_relu_fallback"))

        dropout_rate = hp.Float(f"dropout_{i+1}", min_value=0.0, max_value=0.4, step=0.1, default=0.1)
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_{i+1}"))

    model.add(layers.Dense(num_classes, name="logits"))
    model.add(layers.Activation("softmax", dtype="float32", name="output"))

    lr = hp.Float("learning_rate", min_value=1e-4, max_value=5e-3, sampling="log", default=1e-3)
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

class _HistoryCapture(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.val_acc = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.val_acc.append(logs.get("val_accuracy"))

class TimingTuner(kt.RandomSearch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._trial_info = {}

    def run_trial(self, trial, *args, **kwargs):
        hp = trial.hyperparameters
        batch_size = hp.Choice("batch_size", values=[96, 128, 192, 256], default=128)

        user_callbacks = list(kwargs.get("callbacks", []))
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=4, restore_best_weights=True, verbose=0
        )
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0
        )
        hist_cap = _HistoryCapture()

        kwargs["callbacks"] = user_callbacks + [early_stopping, reduce_lr, hist_cap]
        kwargs["batch_size"] = batch_size

        t0 = time.time()
        history = super().run_trial(trial, *args, **kwargs)
        t1 = time.time()

        val_hist = [v for v in hist_cap.val_acc if v is not None]
        best_val_acc = max(val_hist) if val_hist else None
        epochs_run = len(val_hist) if val_hist else None

        convergence_epoch = None
        if best_val_acc is not None and val_hist:
            threshold = 0.98 * best_val_acc
            for i, v in enumerate(val_hist, start=1):
                if v is not None and v >= threshold:
                    convergence_epoch = i
                    break

        self._trial_info[trial.trial_id] = {
            "total_train_sec": (t1 - t0),
            "epochs_run": epochs_run,
            "convergence_epoch_98pct": convergence_epoch,
            "best_val_accuracy_from_cb": best_val_acc,
        }
        return history

tuner = TimingTuner(
    build_mlp,
    objective=kt.Objective("val_accuracy", direction="max"),
    max_trials=MAX_TRIALS,
    executions_per_trial=EXECUTIONS_PER_TRIAL,
    directory=ART_DIR,
    project_name="mnist_mlp_random_search",
    seed=SEED,
    overwrite=True,
)

fit_args = dict(
    x=x_train,
    y=y_train,
    validation_data=(x_val, y_val),
    epochs=35,
    verbose=2,
)

search_t0 = time.time()
tuner.search(**fit_args)
tuning_time_s = time.time() - search_t0

rows = []
for trial_id, trial in tuner.oracle.trials.items():
    vals = trial.hyperparameters.values.copy()
    vals["trial_id"] = trial_id

    try:
        kt_best = trial.metrics.get_best_value("val_accuracy")
    except Exception:
        kt_best = None
    vals["best_val_accuracy"] = kt_best

    info = getattr(tuner, "_trial_info", {}).get(trial_id, {})
    vals["total_train_sec"] = info.get("total_train_sec")
    vals["epochs_run"] = info.get("epochs_run")
    vals["convergence_epoch_98pct"] = info.get("convergence_epoch_98pct")
    if vals["best_val_accuracy"] is None:
        vals["best_val_accuracy"] = info.get("best_val_accuracy_from_cb")

    rows.append(vals)

df_trials = pd.DataFrame(rows)
trials_csv = os.path.join(ART_DIR, "tuner_summary.csv")
df_trials.to_csv(trials_csv, index=False)

best_hp = tuner.get_best_hyperparameters(1)[0]
best_model = tuner.hypermodel.build(best_hp)

early_stopping_final = keras.callbacks.EarlyStopping(
    monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True, verbose=1
)
reduce_lr_final = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
)

x_train_full = np.concatenate([x_train, x_val], axis=0)
y_train_full = np.concatenate([y_train, y_val], axis=0)
final_batch_size = best_hp.get("batch_size") if "batch_size" in best_hp.values else 128

hist = best_model.fit(
    x_train_full, y_train_full,
    validation_split=0.1,
    epochs=60,
    batch_size=final_batch_size,
    callbacks=[early_stopping_final, reduce_lr_final],
    verbose=2,
)

test_loss, test_acc = best_model.evaluate(x_test, y_test, verbose=0)
print("\n===== FINAL EVALUATION =====")
print(json.dumps(best_hp.values, indent=2))
print(f"Tuning time: {tuning_time_s/60:.2f} min")
print(f"Test accuracy: {test_acc*100:.2f}%")

with open(os.path.join(ART_DIR, "best_hyperparameters.json"), "w") as f:
    json.dump(best_hp.values, f, indent=2)
best_model.save(os.path.join(ART_DIR, "best_model.h5"))

def save_learning_curves(history, stub):
    plt.figure()
    plt.plot(history.history.get("accuracy", []), label="train_acc")
    plt.plot(history.history.get("val_accuracy", []), label="val_acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Learning Curve (Accuracy)")
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{stub}_acc.png"), dpi=150); plt.close()

    plt.figure()
    plt.plot(history.history.get("loss", []), label="train_loss")
    plt.plot(history.history.get("val_loss", []), label="val_loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Learning Curve (Loss)")
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{stub}_loss.png"), dpi=150); plt.close()

save_learning_curves(hist, "learning_curve_best_model")

y_pred = np.argmax(best_model.predict(x_test, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(num_classes)))
plt.figure()
disp.plot(values_format="d")
plt.title("Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

def scatter_hp(df, hp_name, title, filename):
    if hp_name in df.columns and "best_val_accuracy" in df.columns:
        x = df[hp_name]
        if not np.issubdtype(x.dtype, np.number):
            x = pd.Categorical(x).codes
        y = df["best_val_accuracy"]
        plt.figure()
        plt.scatter(x, y, alpha=0.75)
        plt.xlabel(hp_name); plt.ylabel("Best Val Accuracy"); plt.title(title)
        plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, filename), dpi=150); plt.close()

scatter_hp(df_trials, "n_hidden", "Val Accuracy vs. #Hidden Layers", "hp_n_hidden_vs_acc.png")
scatter_hp(df_trials, "units_1", "Val Accuracy vs. Units (Layer 1)", "hp_units1_vs_acc.png")
scatter_hp(df_trials, "batch_size", "Val Accuracy vs. Batch Size", "hp_batchsize_vs_acc.png")
scatter_hp(df_trials, "learning_rate", "Val Accuracy vs. Learning Rate", "hp_lr_vs_acc.png")

def scatter_xy(df, xcol, ycol, title, filename, xlabel=None, ylabel=None):
    if xcol in df.columns and ycol in df.columns:
        plt.figure()
        plt.scatter(df[xcol], df[ycol], alpha=0.75)
        plt.xlabel(xlabel or xcol); plt.ylabel(ylabel or ycol); plt.title(title)
        plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, filename), dpi=150); plt.close()

scatter_xy(df_trials, "total_train_sec", "best_val_accuracy",
           "Training Time vs Best Val Accuracy", "time_vs_valacc.png",
           xlabel="Total Train Time (s)", ylabel="Best Val Accuracy")

scatter_xy(df_trials, "convergence_epoch_98pct", "best_val_accuracy",
           "Convergence (Epochs to 98% of Best Val Acc) vs Accuracy", "convergence_vs_valacc.png",
           xlabel="Epochs to 98% of Trial Best Val Acc", ylabel="Best Val Accuracy")

def bar_topk(df, k=KEEP_TOP):
    df_ok = df.dropna(subset=["best_val_accuracy", "total_train_sec"]).copy()
    df_ok = df_ok.sort_values("best_val_accuracy", ascending=False).head(k)
    if df_ok.empty:
        return
    idx = np.arange(len(df_ok))
    width = 0.4
    plt.figure()
    plt.bar(idx - width/2, df_ok["best_val_accuracy"].values, width, label="Best Val Acc")
    plt.bar(idx + width/2, df_ok["total_train_sec"].values, width, label="Train Time (s)")
    plt.xticks(idx, df_ok["trial_id"].astype(str), rotation=30, ha="right")
    plt.ylabel("Value"); plt.title(f"Top-{k} Trials: Accuracy & Time")
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.4, axis="y"); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topk_trials_acc_and_time.png"), dpi=150); plt.close()

bar_topk(df_trials, k=KEEP_TOP)

with open(os.path.join(ART_DIR, "summary.txt"), "w") as f:
    f.write("Hyperparameter Tuning of a Deep MLP on the MNIST Dataset Using Keras Tuner\n")
    f.write("="*75 + "\n")
    f.write(f"Tuning time (s): {tuning_time_s:.2f}\n")
    f.write(f"Best hyperparameters:\n{json.dumps(best_hp.values, indent=2)}\n")
    f.write(f"Test accuracy: {test_acc*100:.2f}%\n")

print("\nArtifacts saved:")
print(" - Trials CSV:", os.path.abspath(os.path.join(ART_DIR, "tuner_summary.csv")))
print(" - Best HP JSON:", os.path.abspath(os.path.join(ART_DIR, "best_hyperparameters.json")))
print(" - Best Model:", os.path.abspath(os.path.join(ART_DIR, "best_model.h5")))

