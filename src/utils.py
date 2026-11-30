"""Activation, loss, encoding, dataset, and plotting utilities."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from sklearn.datasets import make_blobs, make_moons


# ---------------------------------------------------------------------------
# Activations and loss
# ---------------------------------------------------------------------------

def sigmoid(x):
    """Element-wise sigmoid activation."""
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    """Derivative of the sigmoid: s(x) * (1 - s(x))."""
    s = sigmoid(x)
    return s * (1 - s)


def softmax(logits):
    """Row-wise softmax for logits of shape (batch_size, num_classes).

    The row maximum is subtracted before exponentiating for numerical
    stability; this does not change the result.
    """
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def cross_entropy_loss(y_true, y_prob):
    """Average cross-entropy loss.

    Args:
        y_true: One-hot labels, shape (n_samples, n_classes).
        y_prob: Predicted probabilities, shape (n_samples, n_classes).
    """
    n_samples = y_true.shape[0]
    y_prob = np.clip(y_prob, 1e-12, 1.0)  # avoid log(0)
    return -np.sum(y_true * np.log(y_prob)) / n_samples


def one_hot_encode(y, num_classes):
    """Convert integer labels of shape (n_samples,) to one-hot vectors."""
    n_samples = y.shape[0]
    one_hot = np.zeros((n_samples, num_classes))
    one_hot[np.arange(n_samples), y] = 1
    return one_hot


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def create_linearly_separable_dataset():
    """Three well-separated Gaussian blobs with two features."""
    X, y = make_blobs(
        n_samples=30,
        centers=[(-5, -5), (0, 5), (5, -5)],
        cluster_std=0.8,
        random_state=42,
    )
    return X, y


def create_concentric_circles_dataset():
    """Two concentric rings plus a center cluster (three classes)."""
    rng = np.random.default_rng(42)
    n_outer = n_inner = n_center = 100

    theta = rng.uniform(0, 2 * np.pi, n_outer)
    outer = np.column_stack((5 * np.cos(theta), 5 * np.sin(theta)))
    outer += rng.normal(scale=0.05, size=outer.shape)

    theta = rng.uniform(0, 2 * np.pi, n_inner)
    inner = np.column_stack((2 * np.cos(theta), 2 * np.sin(theta)))
    inner += rng.normal(scale=0.05, size=inner.shape)

    center = rng.normal(scale=0.15, size=(n_center, 2))

    X = np.vstack((inner, center, outer))
    y = np.array([0] * n_inner + [1] * n_center + [2] * n_outer)
    return X, y


def create_two_moons_dataset():
    """Two interleaving half-moons with noise (two classes)."""
    return make_moons(n_samples=300, noise=0.15, random_state=42)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _class_colormap(y):
    cmap = plt.cm.RdYlBu
    norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
    return cmap, norm


def _class_legend(ax, y, cmap, norm):
    classes = np.unique(y)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(norm(c)), markersize=10)
        for c in classes
    ]
    ax.legend(handles, [f"Class {c}" for c in classes], loc="best")


def plot_decision_boundary(X, y, model, title, resolution=0.02):
    """Plot a model's decision regions over a 2D dataset and return the figure."""
    fig, ax = plt.subplots()

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution), np.arange(y_min, y_max, resolution))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    cmap, norm = _class_colormap(y)
    ax.contourf(xx, yy, Z, alpha=0.75, cmap=cmap)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", norm=norm, cmap=cmap, s=50)

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(title)
    _class_legend(ax, y, cmap, norm)
    return fig


def plot_dataset(X, y, title, xlabel="Feature 1", ylabel="Feature 2"):
    """Scatter plot of a 2D dataset colored by class."""
    fig, ax = plt.subplots()
    cmap, norm = _class_colormap(y)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", norm=norm, cmap=cmap, s=50)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _class_legend(ax, y, cmap, norm)
    return fig
