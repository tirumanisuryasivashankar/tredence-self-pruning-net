# The Self-Pruning Neural Network: Case Study

## Overview
This repository contains the implementation of a custom `PrunableLinear` PyTorch layer and a feed-forward neural network trained on CIFAR-10. The network is designed to dynamically prune its own weights during training by utilizing a custom L1 sparsity regularization loss on learnable gate parameters.

## Why an L1 Penalty on Sigmoid Gates Encourages Sparsity
In our network, each weight is multiplied by a gate value derived from `sigmoid(gate_scores)`. To force the network to prune unnecessary connections, we must push these gate values to `0`. 

If we use standard Cross-Entropy loss alone, the network will keep all gates active to maximize its parameter space and minimize classification error. By adding an L1 norm penalty (the sum of the absolute values of the gates, which in the case of a sigmoid output are always positive), we introduce a constant, linear cost for every active gate. 

Because the derivative of the L1 norm is constant, the optimizer applies a steady downward pressure on all `gate_scores` during backpropagation. To minimize the overall `Total Loss`, the network is forced to prioritize keeping only the gates essential for accuracy (minimizing classification loss) while letting the optimizer push the non-essential gates to `0` (minimizing the sparsity loss). This results in a highly sparse network architecture.

## Results Summary (15 Epochs, 0.05 Threshold)

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
| :--- | :--- | :--- |
| 0.0 | 54.32% | 0.00% |
| 0.005 | 51.72% | 99.97% |
| 0.01 | 48.78% | 99.99% |

*Note: Sparsity level is calculated as the percentage of weights with a gate value below `0.05`.*

## Gate Value Distribution

The following plot demonstrates the distribution of the final gate values for the network trained with λ = 0.01. A successful pruning mechanism results in a massive spike near 0.0 (the completely pruned weights) and a very small distribution of retained, essential weights.

![Gate Distribution](gate_distribution.png)