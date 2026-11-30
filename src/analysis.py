"""Experiments run with the from-scratch network. Figures are saved to ../plots/."""

import time
from os import makedirs
from os.path import abspath, dirname, join

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from neural_network import NeuralNetwork
from utils import (
    create_concentric_circles_dataset,
    create_linearly_separable_dataset,
    create_two_moons_dataset,
    cross_entropy_loss,
    one_hot_encode,
    plot_decision_boundary,
)

PLOTS_DIR = join(dirname(abspath(__file__)), "..", "plots")
makedirs(PLOTS_DIR, exist_ok=True)


def save(fig, name):
    fig.savefig(join(PLOTS_DIR, name))
    plt.close(fig)


def part1():
    """Sanity check: fit a linearly separable dataset."""
    X, y = create_linearly_separable_dataset()

    model = NeuralNetwork(
        input_size=2, hidden_layer_sizes=[4], output_size=3,
        batch_size=8, num_epochs=10, learning_rate=0.1,
        activation_function="linear", random_seed=42,
    )
    model.train(X, y)

    print("Part 1 - Accuracy:", accuracy_score(y, model.predict(X)))
    save(plot_decision_boundary(X, y, model, "Part 1 - Linearly Separable Dataset"), "part1.png")


def part2():
    """Compare depth vs. nonlinearity on concentric circles."""
    X, y = create_concentric_circles_dataset()

    configs = [
        ("Model 1 (no hidden layers)", [], "linear"),
        ("Model 2 (one hidden layer)", [8], "linear"),
        ("Model 3 (one hidden layer + sigmoid activation)", [8], "sigmoid"),
    ]
    for i, (label, hidden, activation) in enumerate(configs, start=1):
        model = NeuralNetwork(
            input_size=2, hidden_layer_sizes=hidden, output_size=3,
            batch_size=8, num_epochs=500, learning_rate=0.02,
            activation_function=activation, random_seed=42,
        )
        model.train(X, y)
        print(f"Part 2 - Model {i} Accuracy:", accuracy_score(y, model.predict(X)))
        save(plot_decision_boundary(X, y, model, f"Part 2 - {label}"), f"part2_model{i}.png")


def part3():
    """Effect of hidden layer width on the two moons dataset."""
    X, y = create_two_moons_dataset()
    hidden_layer_sizes_list = [[], [2], [4], [8], [16], [32]]

    results = []
    for i, hidden in enumerate(hidden_layer_sizes_list, start=1):
        model = NeuralNetwork(
            input_size=2, hidden_layer_sizes=hidden, output_size=2,
            batch_size=8, num_epochs=1000, learning_rate=0.01,
            activation_function="sigmoid", random_seed=42,
        )
        start = time.time()
        model.train(X, y)
        train_time = time.time() - start

        results.append((accuracy_score(y, model.predict(X)), model.num_parameters(), train_time))
        save(plot_decision_boundary(X, y, model, f"Part 3 - hidden_layer_sizes = {hidden}"), f"part3_model{i}.png")

    for i, (accuracy, _, _) in enumerate(results, start=1):
        print(f"Part 3 - Model {i} Accuracy:", accuracy)
    for i, (_, num_params, _) in enumerate(results, start=1):
        print(f"Part 3 - Model {i} # Parameters:", num_params)
    for i, (_, _, train_time) in enumerate(results, start=1):
        print(f"Part 3 - Model {i} train time:", train_time)


def part4():
    """Breast cancer classification with validation-based early stopping."""
    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y  # malignant = 1 (positive class), benign = 0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=43, stratify=y_train
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # num_epochs=1 so the model can be trained one epoch at a time and checkpointed.
    model = NeuralNetwork(
        input_size=30, hidden_layer_sizes=[16], output_size=2,
        batch_size=16, num_epochs=1, learning_rate=0.01,
        activation_function="sigmoid", random_seed=43,
    )
    num_epochs = 3000

    y_train_one_hot = one_hot_encode(y_train, num_classes=2)
    y_val_one_hot = one_hot_encode(y_val, num_classes=2)

    training_losses, validation_losses = [], []
    training_accuracies, validation_accuracies = [], []
    weights_history, biases_history = [], []

    for _ in range(num_epochs):
        model.train(X_train, y_train)
        weights_history.append([w.copy() for w in model.w])
        biases_history.append([b.copy() for b in model.b])

        _, _, y_train_prob = model.forward_pass(X_train)
        _, _, y_val_prob = model.forward_pass(X_val)
        training_losses.append(cross_entropy_loss(y_train_one_hot, y_train_prob))
        validation_losses.append(cross_entropy_loss(y_val_one_hot, y_val_prob))
        training_accuracies.append(accuracy_score(y_train, model.predict(X_train)))
        validation_accuracies.append(accuracy_score(y_val, model.predict(X_val)))

    epochs = range(1, num_epochs + 1)

    fig, ax = plt.subplots()
    ax.plot(epochs, training_losses, label="Training loss")
    ax.plot(epochs, validation_losses, label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Part 4 - Loss Curves")
    ax.legend()
    save(fig, "part4_loss_curves.png")

    fig, ax = plt.subplots()
    ax.plot(epochs, training_accuracies, label="Training accuracy")
    ax.plot(epochs, validation_accuracies, label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Part 4 - Accuracy Curves")
    ax.legend()
    save(fig, "part4_accuracy_curves.png")

    # Restore the checkpoint with the lowest validation loss.
    best = int(np.argmin(validation_losses))
    model.w = [w.copy() for w in weights_history[best]]
    model.b = [b.copy() for b in biases_history[best]]

    y_test_pred = model.predict(X_test)
    print("Part 4 - Optimal Epoch:", best + 1)
    print("Part 4 - Training Accuracy:", accuracy_score(y_train, model.predict(X_train)))
    print("Part 4 - Validation Accuracy:", accuracy_score(y_val, model.predict(X_val)))
    print("Part 4 - Testing Accuracy:", accuracy_score(y_test, y_test_pred))
    print("Part 4 - Confusion Matrix:", confusion_matrix(y_test, y_test_pred))
    print("Part 4 - Precision:", precision_score(y_test, y_test_pred))
    print("Part 4 - Recall:", recall_score(y_test, y_test_pred))
    print("Part 4 - F1-score:", f1_score(y_test, y_test_pred))


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
