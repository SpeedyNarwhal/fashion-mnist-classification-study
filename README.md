# Fashion-MNIST Classification Study
Comparing a from-scratch MLP, CNN, and pretrained ResNet-18 for image classification.
## Overview
Investigating different approaches to classifying 28×28 grayscale clothing images using the Fashion-MNIST dataset.
## Approaches
#### MLP
- We built an MLP model from scratch using NumPy.
#### CNN
- We used PyTorch to build a CNN with 2 convolutional layers and 1 fully connected layer.
#### ResNet-18
- We used a frozen pre-trained ResNet-18 model.
## Results

We evaluated all three architectures on the Fashion-MNIST test set.

| Model | Implementation | Test Accuracy |
|---|---|---:|
| MLP | NumPy (from scratch) | 88.41% |
| CNN | PyTorch | 91.54% |
| ResNet-18 | PyTorch (frozen pretrained) | 87.98% |

We also ran some additional experiments to evaluate design choices.

| Experiment | Main Observation |
|---|---|
| MLP depth | Additional hidden layers provided diminishing returns. |
| MLP normalization | Zero-mean normalization improved performance. |
| MLP regularization | L1/L2 provided less benefit than architectural changes. |
| Data augmentation | Spatial augmentation helped the CNN but not the MLP. |

## What we learned
Through our experiments, we have found that it is far more important to adapt the architecture to the 2D image structure rather than to apply L1/L2 or MLP depth. Adding hidden layers gave diminishing returns and spatial data augmentation hurt the flattened inputs while helping regularize the CNN. Therefore, one hidden layer and zero-mean normalization improved the MLP the most. Because learning 3 × 3 filters directly on the native 28 × 28 photos captures local clothing edges and forms, our two-layer CNN achieves the best test accuracy on FashionMNIST
