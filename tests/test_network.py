"""Unit tests for the utility functions and the NeuralNetwork class."""

import numpy as np
import pytest

import expected_values as ev
from utils import cross_entropy_loss, one_hot_encode, sigmoid_derivative, softmax


def assert_arrays_close(expected, produced):
    assert len(produced) == len(expected)
    for exp, got in zip(expected, produced):
        assert got.shape == exp.shape
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------

def test_sigmoid_derivative():
    x = np.array([-10, -1, 0, 1, 10])
    expected = np.array([4.53958077e-05, 1.96611933e-01, 2.5e-01, 1.96611933e-01, 4.53958077e-05])
    np.testing.assert_allclose(sigmoid_derivative(x), expected, rtol=1e-5)


def test_softmax():
    logits = np.array([[1, 2, 3], [-5, 4, 1]])
    expected = np.array([
        [9.00305732e-02, 2.44728471e-01, 6.65240956e-01],
        [1.17543168e-04, 9.52462158e-01, 4.74202986e-02],
    ])
    np.testing.assert_allclose(softmax(logits), expected, rtol=1e-5)


def test_softmax_is_stable_for_large_logits():
    probs = softmax(np.array([[1000.0, 1001.0, 1002.0]]))
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_cross_entropy_loss():
    y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    y_prob = np.array([[0.8, 0.1, 0.1], [0.7, 0.1, 0.2], [0.6, 0.3, 1]])
    assert cross_entropy_loss(y_true, y_prob) == pytest.approx(0.8419095481027518)


@pytest.mark.parametrize("labels, expected", [
    ([0, 1, 0, 2], [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]),
    ([0, 2, 0, 2], [[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]]),
])
def test_one_hot_encode(labels, expected):
    np.testing.assert_array_equal(one_hot_encode(np.array(labels), num_classes=3), np.array(expected))


# ---------------------------------------------------------------------------
# NeuralNetwork
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model, w_expected, b_expected", ev.initialize_parameters_data())
def test_initialize_parameters(model, w_expected, b_expected):
    assert_arrays_close(w_expected, model.w)
    assert_arrays_close(b_expected, model.b)


@pytest.mark.parametrize("model, X, z_expected, a_expected, y_prob_expected", ev.forward_pass_data())
def test_forward_pass(model, X, z_expected, a_expected, y_prob_expected):
    z, a, y_prob = model.forward_pass(X)
    assert_arrays_close(z_expected, z)
    assert_arrays_close(a_expected, a)
    np.testing.assert_allclose(y_prob, y_prob_expected, rtol=1e-5)


@pytest.mark.parametrize("model, X, y, w_expected, b_expected", ev.backward_pass_data())
def test_backward_pass(model, X, y, w_expected, b_expected):
    z, a, y_prob = model.forward_pass(X)
    model.backward_pass(y, z, a, y_prob)
    assert_arrays_close(w_expected, model.w)
    assert_arrays_close(b_expected, model.b)


@pytest.mark.parametrize("model, X, y, w_expected, b_expected", ev.train_data())
def test_train(model, X, y, w_expected, b_expected):
    model.train(X, y)
    assert_arrays_close(w_expected, model.w)
    assert_arrays_close(b_expected, model.b)


@pytest.mark.parametrize("model, X, y_expected", ev.predict_data())
def test_predict(model, X, y_expected):
    np.testing.assert_array_equal(model.predict(X), y_expected)


def test_unknown_activation_raises():
    model = ev.NeuralNetwork(
        input_size=2, hidden_layer_sizes=[3], output_size=2,
        batch_size=4, num_epochs=1, learning_rate=0.1, activation_function="relu",
    )
    with pytest.raises(ValueError):
        model.forward_pass(np.zeros((1, 2)))
