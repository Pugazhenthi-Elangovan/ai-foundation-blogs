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

The scripts expect the MNIST pickle at the **repo root**:

```
ai-foundation-blogs/MNIST_dataset.pkl
```

This is the Nielsen-formatted MNIST pickle used by the post:
<https://github.com/mnielsen/neural-networks-and-deep-learning/tree/master/data>

> `MNIST_dataset.pkl` is intentionally git-ignored (local-only). Download it separately and place it at the repo root.

## Run

The scripts load `MNIST_dataset.pkl` from the **current working directory**. Since the pickle lives at the repo root, run the scripts from the repo root:

```bash
# from ai-foundation-blogs/
python blog-1/train_without_layers.py
python blog-1/train_with_1_layers.py
```

(Alternatively, `cd blog-1` and symlink/copy `MNIST_dataset.pkl` into that folder, or change the path in the script.)
