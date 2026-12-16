# Fashion-MNIST Classification Study

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SpeedyNarwhal/fashion-mnist-classification-study/blob/main/notebooks/fashion_mnist_study.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)

How much does architecture matter for small image classification tasks? This project compares three models on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist):

1. A **multilayer perceptron written from scratch in NumPy**, including forward and backward passes, mini-batch SGD, and L1/L2 regularization.
2. A **small convolutional neural network** in PyTorch.
3. **Transfer learning** from a frozen, ImageNet-pretrained **ResNet-18**, which is also evaluated on CIFAR-10.

We tested each design choice in a controlled experiment that changes one factor at a time.

📄 **[Read the full report (PDF)](report/writeup.pdf)** · 📓 **[View the notebook](notebooks/fashion_mnist_study.ipynb)**

## Key results

| Model | Implementation | Test accuracy |
|---|---|---:|
| **CNN** (2 conv layers + 1 hidden FC layer) | PyTorch | **91.54%** |
| MLP (2 × 256 hidden, ReLU) | NumPy, from scratch | 88.41% |
| ResNet-18 (frozen) + 2-layer head | PyTorch, ImageNet weights | 87.98% |

**Takeaway:** an architecture that respects the 2D structure of the image matters far more than making an MLP deeper or tuning its regularization. A small CNN trained for 10 epochs beats every MLP variant we tried. It also beats a frozen ImageNet backbone, whose features were learned on very different, natural RGB images.

## Dataset and setup

- **Fashion-MNIST:** 70,000 grayscale 28×28 images of clothing in 10 balanced classes.
- **Split:** the official 60k training set is split 80/20 into **48,000 train / 12,000 validation** (seed 67). The official **10,000-image test set** is used only for final evaluation.
- **Preprocessing:** z-score normalization using the mean and standard deviation of the training split only, to avoid leakage. Images are flattened to 784-dimensional vectors for the MLP.
- **Hardware:** Google Colab with a single T4 GPU.

## Experiments

### 1. MLP from scratch (NumPy)

The MLP class implements Xavier-style initialization, ReLU, tanh and Leaky-ReLU activations, a softmax/cross-entropy loss, backpropagation and mini-batch SGD. Unless stated otherwise, models train for 20 epochs with learning rate 0.01 and batch size 64.

| Experiment | Configuration | Test accuracy |
|---|---|---:|
| Depth | 0 hidden layers (linear softmax) | 84.03% |
| | 1 hidden layer (256) | 87.71% |
| | 2 hidden layers (256, 256) | 88.41% |
| Activation (2 hidden layers) | ReLU | 88.41% |
| | tanh | 87.67% |
| | Leaky-ReLU | 87.71% |
| Regularization (best λ on validation) | L1, λ = 1e-5 | 87.96% |
| | L2, λ = 1e-4 | 87.87% |
| Input normalization | Without normalization | 86.49% |
| Data augmentation | L2 MLP + flips, ±10° rotations, random crops | 84.25% |

- **Non-linearity is what matters.** Adding the first hidden layer gives about 3.7 points. A second layer adds less than 1 point, and the choice of activation changes the result by under 1 point.
- **Regularization didn't help.** The baseline was not overfitting much, so L1/L2 narrowed the train/validation gap but slightly reduced test accuracy.
- **Normalization speeds up convergence.** Without centering, the initial loss is about 3× higher and training converges much more slowly.

<p align="center">
  <img src="figures/mlp_normalization_curves.png" width="85%" alt="MLP loss and accuracy curves with and without input normalization">
</p>

- **Augmentation hurts the MLP.** Once an image is flattened, a 2-pixel shift moves every feature to a different input unit, so the MLP cannot take advantage of spatial invariance.

<p align="center">
  <img src="figures/mlp_augmentation_curves.png" width="85%" alt="MLP loss and accuracy curves with and without data augmentation">
</p>

### 2. Convolutional neural network (PyTorch)

The network is `Conv(32, 3×3) → ReLU → MaxPool → Conv(64, 3×3) → ReLU → MaxPool → FC(256) → FC(10)`, trained with Adam. We chose a learning rate of 1e-3 from a 5-epoch sweep over {1e-4, 1e-3, 1e-2}, then trained for 10 epochs.

| Configuration | Test accuracy | Training time (T4) |
|---|---:|---:|
| CNN | **91.54%** | 142 s |
| CNN + data augmentation | 91.33% | 239 s |

Without augmentation, the CNN starts overfitting after about 4 epochs: validation loss rises while training loss keeps falling. With augmentation, the training and validation curves stay close together and validation loss is still decreasing at epoch 10. This suggests that a longer schedule would let the augmented model pull ahead. The same augmentation that hurt the MLP acts as a useful regularizer for the CNN.

<p align="center">
  <img src="figures/cnn_augmentation_curves.png" width="85%" alt="CNN loss and accuracy curves with and without data augmentation">
</p>

### 3. Transfer learning with a frozen ResNet-18

We used an ImageNet-pretrained ResNet-18 with its convolutional backbone frozen; we checked with an assertion that the backbone weights stay unchanged. Grayscale images are copied into 3 channels, resized to 224×224 and normalized with ImageNet statistics. Only a new fully connected head is trained (Adam, lr 1e-3, 5 epochs, with augmentation). The best checkpoint is chosen by validation accuracy.

| Head | Trainable parameters | Validation accuracy |
|---|---:|---:|
| 512 → 10 | 5,130 | 86.82% |
| **512 → 256 → 10** | 133,898 | **88.35%** |
| 512 → 256 → 256 → 10 | 199,690 | 87.98% |

With the 2-layer head, the model reaches **87.98%** test accuracy on Fashion-MNIST and **86.38%** on CIFAR-10 (40k/10k/10k split). Because only the head is trained, this is much cheaper than training the CNN. However, ImageNet features learned from natural RGB photos do not fit small, centered grayscale clothing images as well as a CNN trained directly on 28×28 inputs.

<p align="center">
  <img src="figures/resnet18_fashionmnist_curves.png" width="85%" alt="Frozen ResNet-18 train, validation and test curves on Fashion-MNIST">
</p>

## Running it

**In Colab (recommended):** click the badge at the top. Select a GPU runtime (*Runtime → Change runtime type → T4 GPU*), then choose *Run all*. Datasets download automatically.

**Locally:**

```bash
git clone https://github.com/SpeedyNarwhal/fashion-mnist-classification-study.git
cd fashion-mnist-classification-study
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/fashion_mnist_study.ipynb
```

The notebook downloads Fashion-MNIST and CIFAR-10 into `./data`. The transfer-learning section writes CSVs, plots and the trained head into `./results_q8_q9`. A CUDA GPU is strongly recommended for the CNN and ResNet-18 sections. The NumPy MLP runs on the CPU.

## Repository structure

```
├── notebooks/
│   └── fashion_mnist_study.ipynb   # All code and experiments, with saved outputs
├── report/
│   └── writeup.pdf                 # Full write-up with methodology and discussion
├── figures/                        # Plots used in this README
└── requirements.txt
```

## Team and contributions

This was a group project for McGill's COMP 551 course, completed in November 2026.

- **Laurier Lefebvre:** data loading, analysis and preprocessing; NumPy MLP implementation; depth and activation experiments; report writing.
- **Zi Feng Jamin Ng:** regularization, normalization and augmentation experiments; CNN; report writing.
- **Henok Ademtew:** transfer learning with ResNet-18 on Fashion-MNIST and CIFAR-10; report writing.

## References

- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* 2017.
- A. Krizhevsky, G. Hinton. *Learning Multiple Layers of Features from Tiny Images.* Technical report, University of Toronto, 2009.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
