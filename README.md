# Task 1: 2-Layer Neural Network from Scratch (NumPy)

Binary classification (malignant vs. benign) on the Breast Cancer Wisconsin Diagnostic dataset, using only Python and NumPy.

## What I built
- 2-layer network: 30 inputs → 16 hidden neurons (ReLU) → 1 output neuron (sigmoid)
- Written by hand: parameter initialisation (He), forward propagation, binary cross-entropy loss, backpropagation, gradient descent loop and accuracy
- No ML libraries at all: data loading, splitting, standardisation, model, loss and metrics are all my own NumPy code
- Matrix shapes are commented on every step, e.g. `# Z1: (16, m)`

## Data
- 569 samples, 30 numeric features; M → 1, B → 0
- Split: 455 train / 114 test
- Features standardised with the **training** mean and standard deviation only, so no test information leaks into training

## Results (α = 0.1, 1000 epochs)
| Model | Train accuracy | Test accuracy | Final loss |
|---|---|---|---|
| 2-layer network | 99.56% | 96.49% | 0.0229 |
| Logistic regression (baseline) | 99.12% | 97.37% | 0.0523 |

- The test set has only 114 samples, so each mistake costs about 0.9%
- The small train/test gap suggests mild overfitting
- Logistic regression matched the network on test accuracy (111 vs. 110 correct out of 114), a difference of one sample, so it is not meaningful
- The network reaches a lower training loss, but the extra capacity did not help on unseen data: this dataset is close to linearly separable, so a single linear boundary is nearly enough

![Neural network vs. logistic regression training loss](model_comparison.png)

- Logistic regression starts lower (ln 2 ≈ 0.693, since W = 0 predicts 0.5 for every sample) and falls faster at first
- The curves cross at about epoch 40–50, after which the network keeps improving and ends near 0.023 vs. 0.052

## Learning-rate experiment
Same seed, split and epochs for every run.

| α | Final loss | What happened |
|---|---|---|
| 0.001 | 0.329 | Too small: loss falls smoothly but has not converged |
| 0.1 | 0.023 | Best: fast drop, then a slow tail as gradients shrink |
| 10.0 | NaN | Diverges: steps overshoot, loss bounces between about 12 and 32, weights overflow at about epoch 153 |

- At α = 10 the weights grow, `exp(-Z)` overflows, values become inf, inf − inf gives NaN, and every later epoch stays NaN
- The loss stays bounded below about 32 only because the prediction is clipped inside the loss

_Plots: `loss_curve.png` (α = 0.1) and `lr_comparison.png` (all three rates, log scale)._

## How to run
1. `pip install numpy matplotlib`
2. Place the dataset file next to the notebook
3. Run `task1.ipynb` (rename to match your file) from top to bottom

## AI tool declaration
Tool used: Claude (chat assistant). It was used for guidance only, not as a coding agent.

| Area | What Claude did | What I did |
|---|---|---|
| Learning resources | Suggested sources (3Blue1Brown, Nielsen's book, CS231n) | Studied them |
| Math | Wrote out the 15 equations (forward pass, loss, backprop, updates) and explained the chain rule behind dZ2 | Checked them by hand on a 2-sample example (forward pass, loss, gradients) and derived logistic regression's gradients on paper |
| Code | Reviewed my code and pointed out issues (`rand` vs `randn`, zero init for b1, summation axis for db1, an internal NumPy import) | Wrote all the code: data loading, split, standardisation, initialisation, forward and backward pass, loss, training loop, accuracy and the logistic regression baseline; fixed the issues |
| Experiments | Helped me interpret results (learning rates, NaN divergence, model comparison) | Ran every experiment and made all plots |
| Writing | Drafted the wording of the learning-rate explanations and this README | Checked that every statement matches my results and can explain each one |

- All code in this repository was written by me, and I can explain every line
