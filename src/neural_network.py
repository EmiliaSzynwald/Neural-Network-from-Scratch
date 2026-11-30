"""A fully connected neural network for multiclass classification, built with NumPy."""

import numpy as np

from utils import one_hot_encode, softmax, sigmoid, cross_entropy_loss, sigmoid_derivative

ACTIVATIONS = ("sigmoid", "linear")


class NeuralNetwork:
    """Fully connected network trained with mini-batch gradient descent.

    Hidden layers use a sigmoid or linear activation; the output layer uses
    softmax with cross-entropy loss.
    """

    def __init__(
        self,
        input_size,
        hidden_layer_sizes,
        output_size,
        batch_size,
        num_epochs,
        learning_rate,
        activation_function,
        random_seed=42,
    ):
        np.random.seed(random_seed)

        self.input_size = input_size                    # nodes in the input layer
        self.hidden_layer_sizes = hidden_layer_sizes    # list of hidden layer sizes
        self.output_size = output_size                  # nodes in the output layer
        self.batch_size = batch_size                    # samples per mini-batch
        self.num_epochs = num_epochs                    # training epochs
        self.learning_rate = learning_rate              # gradient descent step size
        self.activation_function = activation_function  # "sigmoid" or "linear"

        self.w, self.b = self.initialize_parameters()

    def initialize_parameters(self):
        """Weights ~ N(0, 1), biases = 0.

        Returns:
            w: list of 2D weight matrices, one per layer.
            b: list of 1D bias vectors, one per layer.
        """
        layer_sizes = [self.input_size] + self.hidden_layer_sizes + [self.output_size]
        w, b = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            w.append(np.random.randn(fan_in, fan_out))
            b.append(np.zeros(fan_out))
        return w, b

    def _activate(self, z):
        if self.activation_function == "sigmoid":
            return sigmoid(z)
        if self.activation_function == "linear":
            return z.copy()
        raise ValueError(f"Unknown activation {self.activation_function!r}; expected one of {ACTIVATIONS}")

    def _activation_derivative(self, z):
        if self.activation_function == "sigmoid":
            return sigmoid_derivative(z)
        if self.activation_function == "linear":
            return np.ones_like(z)
        raise ValueError(f"Unknown activation {self.activation_function!r}; expected one of {ACTIVATIONS}")

    def forward_pass(self, X):
        """Run X of shape (batch_size, input_size) through the network.

        Returns:
            z: pre-activations for every layer.
            a: activations, starting with the input X (no entry for the output layer).
            y_prob: softmax probabilities of the final layer.
        """
        z, a = [], [X]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            z_layer = a[-1] @ w + b
            z.append(z_layer)
            if i < len(self.w) - 1:
                a.append(self._activate(z_layer))

        y_prob = softmax(z[-1])
        return z, a, y_prob

    def backward_pass(self, y_true, z, a, y_prob):
        """Backpropagate the loss and take one gradient descent step.

        Args:
            y_true: one-hot labels, shape (batch_size, num_classes).
            z, a, y_prob: outputs of forward_pass for the same batch.
        """
        m = y_true.shape[0]
        grads_w = [None] * len(self.w)
        grads_b = [None] * len(self.b)

        # Softmax + cross-entropy gives a simple gradient w.r.t. the logits.
        delta = (y_prob - y_true) / m
        grads_w[-1] = a[-1].T @ delta
        grads_b[-1] = delta.sum(axis=0)

        # Propagate the error backward through the hidden layers.
        for layer in range(len(self.w) - 2, -1, -1):
            delta = (delta @ self.w[layer + 1].T) * self._activation_derivative(z[layer])
            grads_w[layer] = a[layer].T @ delta
            grads_b[layer] = delta.sum(axis=0)

        for i in range(len(self.w)):
            self.w[i] -= self.learning_rate * grads_w[i]
            self.b[i] -= self.learning_rate * grads_b[i]

    def train(self, X, y):
        """Train with mini-batch gradient descent.

        Args:
            X: features, shape (num_examples, num_features).
            y: integer class labels, shape (num_examples,).

        Returns:
            Average training loss for each epoch.
        """
        n = X.shape[0]
        y = one_hot_encode(y, self.output_size)
        training_loss = []

        for _ in range(self.num_epochs):
            batch_losses = []
            for start in range(0, n, self.batch_size):
                X_batch = X[start:start + self.batch_size]
                y_batch = y[start:start + self.batch_size]

                z, a, y_prob = self.forward_pass(X_batch)
                batch_losses.append(cross_entropy_loss(y_batch, y_prob))
                self.backward_pass(y_batch, z, a, y_prob)

            training_loss.append(np.mean(batch_losses))

        return training_loss

    def predict(self, X):
        """Return the most likely class for each row of X."""
        _, _, y_prob = self.forward_pass(X)
        return np.argmax(y_prob, axis=1)

    def num_parameters(self):
        """Total number of trainable weights and biases."""
        return sum(w.size for w in self.w) + sum(b.size for b in self.b)
