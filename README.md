# Neural Network from Scratch

[![pytest](https://github.com/EmiliaSzynwald/neural-network-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/EmiliaSzynwald/neural-network-from-scratch/actions/workflows/tests.yml)

A fully connected neural network implemented from scratch in NumPy, without deep learning frameworks. The forward pass, backpropagation, softmax cross-entropy loss, and mini-batch gradient descent are written by hand and used to study how network architecture, activation functions, and model size affect learning.

## Key Results

| Experiment | Result |
|---|---|
| Linear vs. nonlinear activations (concentric circles) | Linear networks reach 22–27% accuracy, while one sigmoid hidden layer reaches **100%** |
| Model complexity (two moons) | Training accuracy rises from 87% to **95.3%** as the hidden layer grows from 0 to 32 neurons |
| Breast cancer classification | **95.6%** test accuracy and **97.6%** recall on malignant tumors with validation-based early stopping |

<table>
  <tr>
    <td><img src="plots/part2_model3.png" width="400"></td>
    <td><img src="plots/part4_loss_curves.png" width="400"></td>
  </tr>
  <tr>
    <td align="center">Sigmoid network separating concentric circles</td>
    <td align="center">Loss curves with optimal epoch at 847</td>
  </tr>
</table>

## Features

- Fully connected networks with any number of hidden layers
- Sigmoid or linear hidden activations with a softmax output layer
- Backpropagation and mini-batch gradient descent
- Numerically stable softmax and cross-entropy loss
- Decision boundary plotting for 2D datasets
- A pytest suite that checks every component against reference values

## Installation and Usage

```bash
git clone https://github.com/EmiliaSzynwald/neural-network-from-scratch.git
cd neural-network-from-scratch

conda env create -f environment.yml
conda activate nn-from-scratch
```

Run the tests.

```bash
python -m pytest
```

Reproduce every experiment and figure. Figures are saved to `plots/`.

```bash
cd src
python analysis.py
```

All experiments use fixed random seeds, so results are fully reproducible.

## Results

### Linearly Separable Data

A small linear network separates three Gaussian clusters with **100%** training accuracy, confirming the implementation works end to end.

<img src="plots/part1.png" width="420">

### Hidden Layers vs. Nonlinear Activations

Three models trained on a concentric circles dataset.

| Model | Architecture | Training accuracy |
|---|---|---|
| 1 | No hidden layers | 22% |
| 2 | One hidden layer (8 neurons), linear activation | 27% |
| 3 | One hidden layer (8 neurons), sigmoid activation | **100%** |

<table>
  <tr>
    <td><img src="plots/part2_model1.png" width="280"></td>
    <td><img src="plots/part2_model2.png" width="280"></td>
    <td><img src="plots/part2_model3.png" width="280"></td>
  </tr>
</table>

Adding a hidden layer alone does not make a network more expressive, since stacking linear layers still produces a linear function. Models 1 and 2 both draw a single straight boundary through the rings. The sigmoid activation in Model 3 allows closed, nested decision regions that match the data.

### Model Complexity

Six sigmoid networks trained on the two moons dataset, varying only the hidden layer size.

| Hidden neurons | Parameters | Training accuracy |
|---|---|---|
| 0 | 6 | 87.3% |
| 2 | 12 | 87.3% |
| 4 | 22 | 87.0% |
| 8 | 42 | 93.0% |
| 16 | 82 | 94.0% |
| 32 | 162 | **95.3%** |

<table>
  <tr>
    <td><img src="plots/part3_model1.png" width="280"></td>
    <td><img src="plots/part3_model4.png" width="280"></td>
    <td><img src="plots/part3_model6.png" width="280"></td>
  </tr>
  <tr>
    <td align="center">0 neurons</td>
    <td align="center">8 neurons</td>
    <td align="center">32 neurons</td>
  </tr>
</table>

Small networks produce nearly straight boundaries that cannot follow the curve of the moons. From 8 neurons on, the boundary bends into the gap between them. Larger networks fit the data better at the cost of more parameters, longer training, and a higher risk of overfitting.

### Breast Cancer Classification

A 30 → 16 → 2 network trained for 3,000 epochs on the Breast Cancer Wisconsin dataset, with weights saved after every epoch. Validation loss reaches its minimum at **epoch 847** and then slowly rises, showing mild overfitting, so the weights from that epoch are restored.

<table>
  <tr>
    <td><img src="plots/part4_loss_curves.png" width="400"></td>
    <td><img src="plots/part4_accuracy_curves.png" width="400"></td>
  </tr>
</table>

| Metric (test set, malignant as positive) | Value |
|---|---|
| Accuracy | 95.6% |
| Precision | 91.1% |
| Recall | **97.6%** |
| F1-score | 94.3% |

The model identifies 41 of 42 malignant tumors with 4 false positives. Recall is the key metric for cancer diagnosis, since a missed malignant tumor is far more costly than a false alarm. Possible improvements include cross-validation in place of a single split, automatic early stopping, and regularization.

## Project Structure

```
neural-network-from-scratch/
├── src/
│   ├── neural_network.py   # NeuralNetwork class (init, forward, backward, train, predict)
│   ├── utils.py            # activations, loss, one-hot encoding, datasets, plotting
│   └── analysis.py         # experiments, saves figures to plots/
├── tests/
│   ├── test_network.py     # pytest suite
│   ├── expected_values.py  # reference outputs used by the tests
│   └── conftest.py
├── plots/                  # generated figures
└── environment.yml
```

## Acknowledgments

Developed for the *Neural Networks and Deep Learning* course at Hofstra University (Fall 2026). The course provided the function signatures, dataset helpers, and reference test values.