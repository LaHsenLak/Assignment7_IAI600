import sys
import time
from matplotlib import pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

import keras_tuner as kt

from RandomSearchTuner import RandomSearchTuner


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_preprocess_mnist():
    (X_train_full, y_train_full), (X_test, y_test) = keras.datasets.mnist.load_data()

    X_train_full = X_train_full.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    X_valid = X_train_full[:5000]
    y_valid = y_train_full[:5000]
    X_train = X_train_full[5000:]
    y_train = y_train_full[5000:]

    return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)


def build_baseline_model(input_shape=(28, 28)) -> keras.Model:
    model = keras.models.Sequential([
        keras.layers.Flatten(input_shape=input_shape),
        keras.layers.Dense(300, activation="relu"),
        keras.layers.Dense(100, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.SGD(learning_rate=0.01),
        metrics=["accuracy"],
    )
    return model


def train_baseline_model(X_train, y_train, X_valid, y_valid):
    model = build_baseline_model(input_shape=(28, 28))

    print("\nTraining baseline MLP model")
    start_time = time.perf_counter()
    history = model.fit(X_train, y_train, epochs=20, batch_size=128, validation_data=(X_valid, y_valid),
        verbose=2,
    )
    training_time = time.perf_counter() - start_time
    print(f"Baseline training time: {training_time:.2f} seconds")
    return model, history, training_time


def build_tunable_model(hp: kt.HyperParameters) -> keras.Model:
    n_hidden = hp.Int("n_hidden", min_value=1, max_value=10, step=1)
    units = hp.Int("units", min_value=64, max_value=1024, step=64)
    learning_rate = hp.Float("learning_rate", min_value=1e-5, max_value=1e-3, sampling="log")

    model = keras.models.Sequential()
    model.add(keras.layers.Flatten(input_shape=(28, 28)))

    for _ in range(n_hidden):
        model.add(keras.layers.Dense(units=units, activation="relu"))

    model.add(keras.layers.Dense(10, activation="softmax"))

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss="sparse_categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    return model


def run_hyperparameter_tuning(X_train, y_train, X_valid, y_valid, max_trials=15):
    tuner = RandomSearchTuner(hypermodel=build_tunable_model, objective="val_accuracy",
        max_trials=max_trials, executions_per_trial=1, directory="mnist_mlp_kerastuner",
        project_name="deep_mlp_random_search", overwrite=True)

    print("\nHyperparameter tuning with Keras Tuner (RandomSearch)")
    tuner.search(X_train, y_train, epochs=20, validation_data=(X_valid, y_valid), verbose=2)

    tuner.results_summary()
    return tuner


def train_best_model(tuner, X_train, y_train, X_valid, y_valid):
    best_hp = tuner.get_best_hyperparameters(1)[0]
    print("\nBest hyperparameters found")
    for hp_name in best_hp.values.keys():
        print(f"{hp_name}: {best_hp.get(hp_name)}")

    best_model = tuner.hypermodel.build(best_hp)

    batch_size = best_hp.get("batch_size")
    if batch_size is None:
        batch_size = 128

    print("\nTraining best-found MLP model")
    start_time = time.perf_counter()
    history = best_model.fit(X_train, y_train, epochs=20, batch_size=batch_size, 
        validation_data=(X_valid, y_valid), verbose=2)
    training_time = time.perf_counter() - start_time
    print(f"Tuned model training time: {training_time:.2f} seconds")

    return best_model, history, training_time, best_hp



def get_convergence_epoch(history, threshold=0.001):
    val_acc = np.array(history.history["val_accuracy"])
    improvements = val_acc[1:] - val_acc[:-1]

    count = 0
    for _, imp in enumerate(improvements):
        if imp < threshold:
            count += 1
        else:
            count = 0
    
    return len(val_acc)

def plot_learning_curves(history_baseline, history_tuned, save_prefix="mnist_mlp"):
    plt.figure()
    epochs_b = range(1, len(history_baseline.history["accuracy"]) + 1)
    epochs_t = range(1, len(history_tuned.history["accuracy"]) + 1)

    plt.plot(epochs_b, history_baseline.history["accuracy"], label="Baseline train acc")
    plt.plot(epochs_b, history_baseline.history["val_accuracy"], label="Baseline val acc")
    plt.plot(epochs_t, history_tuned.history["accuracy"], label="Tuned train acc")
    plt.plot(epochs_t, history_tuned.history["val_accuracy"], label="Tuned val acc")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Learning curves – baseline vs tuned MLP")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{save_prefix}_learning_curves_accuracy.png", dpi=300)

    plt.figure()
    plt.plot(epochs_b, history_baseline.history["loss"], label="Baseline train loss")
    plt.plot(epochs_b, history_baseline.history["val_loss"], label="Baseline val loss")
    plt.plot(epochs_t, history_tuned.history["loss"], label="Tuned train loss")
    plt.plot(epochs_t, history_tuned.history["val_loss"], label="Tuned val loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning curves - baseline vs tuned MLP")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{save_prefix}_learning_curves_loss.png", dpi=300)

    plt.close("all")

def plot_model_comparison_bars(baseline_acc, best_acc, baseline_time, best_time, save_prefix="mnist_mlp"):
    models = ["Baseline", "Tuned"]

    plt.figure()

    acc_values = [baseline_acc, best_acc]

    bars = plt.bar(models, acc_values)

    min_acc = min(acc_values)
    max_acc = max(acc_values)
    margin = (max_acc - min_acc) * 0.5 if max_acc != min_acc else 0.01
    plt.ylim(min_acc - margin, max_acc + margin)

    for bar, value in zip(bars, acc_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.ylabel("Test accuracy")
    plt.title("Baseline vs Tuned MLP - Test Accuracy")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_baseline_vs_tuned_accuracy_zoomed.png", dpi=300)
    plt.close()

    plt.figure()

    time_values = [baseline_time, best_time]
    bars = plt.bar(models, time_values)

    min_time = min(time_values)
    max_time = max(time_values)
    margin = (max_time - min_time) * 0.3 if max_time != min_time else 1.0
    plt.ylim(min_time - margin, max_time + margin)

    for bar, value in zip(bars, time_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}s",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.ylabel("Training time (seconds)")
    plt.title("Baseline vs Tuned MLP - Training Time")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_baseline_vs_tuned_time_zoomed.png", dpi=300)
    plt.close()

def plot_convergence_comparison(baseline_conv_epoch, best_conv_epoch, save_prefix="mnist_mlp"):
    models = ["Baseline", "Tuned"]
    conv_values = [baseline_conv_epoch, best_conv_epoch]

    plt.figure()
    bars = plt.bar(models, conv_values)

    min_conv = min(conv_values)
    max_conv = max(conv_values)
    margin = (max_conv - min_conv) * 0.3 if max_conv != min_conv else 1.0
    lower = max(0, min_conv - margin)
    upper = max_conv + margin
    plt.ylim(lower, upper)

    for bar, value in zip(bars, conv_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.ylabel("Epoch of best validation accuracy")
    plt.title("Baseline vs Tuned MLP - Convergence (Epochs)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_baseline_vs_tuned_convergence.png", dpi=300)
    plt.close()


set_seeds(42)

# 1. Load data
(X_train, y_train), (X_valid, y_valid), (X_test, y_test) = load_and_preprocess_mnist()

# 2. Baseline model
baseline_model, baseline_history, baseline_train_time = train_baseline_model(
    X_train, y_train, X_valid, y_valid
)
baseline_test_loss, baseline_test_acc = baseline_model.evaluate(
    X_test, y_test, verbose=0
)
baseline_conv_epoch = get_convergence_epoch(baseline_history)

# 3. Hyperparameter tuning with Keras Tuner (RandomSearch)
tuner = run_hyperparameter_tuning(X_train, y_train, X_valid, y_valid, max_trials=15)

# 4. Train the best model from tuner
best_model, best_history, best_train_time, best_hp = train_best_model(
    tuner, X_train, y_train, X_valid, y_valid
)
best_test_loss, best_test_acc = best_model.evaluate(X_test, y_test, verbose=0)
best_conv_epoch = get_convergence_epoch(best_history)

# 5. Plotting performance
plot_learning_curves(baseline_history, best_history, save_prefix="mnist_mlp")
plot_model_comparison_bars(baseline_test_acc, best_test_acc, baseline_train_time, best_train_time,
    save_prefix="mnist_mlp")
plot_convergence_comparison(baseline_conv_epoch, best_conv_epoch, save_prefix="mnist_mlp")

# 6. Results and comparison
print("\nRESULTS")
print("Baseline model:")
print(f"  Test accuracy:        {baseline_test_acc:.4f}")
print(f"  Training time:        {baseline_train_time:.2f} seconds")
print(f"  Convergence epoch*:   {baseline_conv_epoch}")

print("\nTuned deep MLP model:")
print(f"  Test accuracy:        {best_test_acc:.4f}")
print(f"  Training time:        {best_train_time:.2f} seconds")
print(f"  Convergence epoch*:   {best_conv_epoch}")

print("Best hyperparameters chosen by Keras Tuner:")
for hp_name in best_hp.values.keys():
    print(f"  {hp_name}: {best_hp.get(hp_name)}")

print("\nRelative improvement over baseline (accuracy):")
acc_improvement = best_test_acc - baseline_test_acc
print(f"  Accuracy diff (tuned - baseline): {acc_improvement:.4f}")

if acc_improvement > 0:
    print("  The tuned deep MLP model outperforms the baseline model.")
elif acc_improvement < 0:
    print("  The baseline model performs better; tuning did not improve accuracy.")
else:
    print("  Both models achieve the same test accuracy.")

print("\nDone.")
