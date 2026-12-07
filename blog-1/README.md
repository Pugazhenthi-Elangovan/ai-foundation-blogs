# Blog 1 — Why Neural Networks Work (MNIST)

Code for the post: [Why Neural Network works?](https://scalability.hashnode.dev/why-neural-network-works)

The post builds intuition for neural networks by training a small digit classifier on MNIST (28×28 handwritten digits, 0–9) and watching how architecture choices affect accuracy.

## Files

| File | What it shows | Blog section |
|---|---|---|
| `download_mnist.py` | Downloads MNIST and builds the `data/MNIST_dataset.pkl` used by the scripts. | Setup |
| `train_without_layers.py` | Linear classifier baseline (`784 -> 10`) trained with SGD + cross-entropy. | *Experiment begins* |
| `train_with_1_layers.py` | MLP variants with hidden layers + ReLU (1/2/3 layers). Shows why non-linearity matters. | *Can we increase the accuracy a bit?* / *Activation function* / *More Layers ...* |

## Setup

From the repo root (`ai-foundation-blogs/`):

```bash
pip install -r requirements.txt
```

Then download the dataset into `data/`:

```bash
python blog-1/download_mnist.py
```

This fetches the canonical MNIST dataset and writes `data/MNIST_dataset.pkl` in the layout the scripts expect:

```
((X_train, y_train), (X_val, y_val), (X_test, y_test))
```

with `X` as `float32` arrays of shape `(n, 784)` and `y` as `int64` labels, split into 50,000 train / 10,000 validation / 10,000 test. The file is ~210 MB and is intentionally **git-ignored** (it is generated locally, not stored in the repo).

> Equivalently, the original dataset is the Nielsen-formatted MNIST pickle.
> The upstream source is no longer online, so the downloader reconstructs the same
> data from the canonical MNIST mirror: <https://storage.googleapis.com/cvdf-datasets/mnist/>.

## Run

The scripts load `data/MNIST_dataset.pkl` relative to the **current working directory**, so run them from the repo root:

```bash
# from ai-foundation-blogs/
python blog-1/train_without_layers.py
python blog-1/train_with_1_layers.py
```

## Credits

MNIST dataset, LeCun et al.:

```bibtex
@article{lecun2010mnist,
  title={MNIST handwritten digit database},
  author={LeCun, Yann and Cortes, Corinna and Burges, CJ},
  journal={AT&T Labs [Online]. Available: http://yann.lecun.com/exdb/mnist},
  volume={2},
  year={2010}
}
```
