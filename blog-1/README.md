# Blog 1 — Why Neural Networks Work (MNIST)

Code for the post: [Why Neural Network works?](https://scalability.hashnode.dev/why-neural-network-works)

The post builds intuition for neural networks by training a small digit classifier on MNIST (28×28 handwritten digits, 0–9) and watching how architecture choices affect accuracy.

## Files

| File | What it shows | Blog section |
|---|---|---|
| `train_without_layers.py` | Linear classifier baseline (`784 -> 10`) trained with SGD + cross-entropy. | *Experiment begins* |
| `train_with_1_layers.py` | MLP variants with hidden layers + ReLU (1/2/3 layers). Shows why non-linearity matters. | *Can we increase the accuracy a bit?* / *Activation function* / *More Layers ...* |

## Setup

From the repo root (`ai-foundation-blogs/`):

```bash
pip install -r requirements.txt
```

The scripts expect the MNIST pickle under **`data/`**:

```
ai-foundation-blogs/data/MNIST_dataset.pkl
```

This is the Nielsen-formatted MNIST pickle used by the post:
<https://github.com/mnielsen/neural-networks-and-deep-learning/tree/master/data>

## Run

The scripts load `data/MNIST_dataset.pkl` relative to the **current working directory**, so run them from the repo root:

```bash
# from ai-foundation-blogs/
python blog-1/train_without_layers.py
python blog-1/train_with_1_layers.py
```
