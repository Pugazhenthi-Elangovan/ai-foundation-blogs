# Blog 3 — Convolutional Neural Networks

Code for the post: [Convolutional Neural Networks](https://scalability.hashnode.dev/convolutional-neural-networks)

The post moves from hand-picked convolution kernels to a CNN that *learns* its kernels. It walks through the building blocks — convolution, feature maps, ReLU, max pooling, flatten, linear layers, and softmax/cross-entropy — then trains a small CNN on MNIST and compares it with the plain neural network from blog 1.

## Files

| File | What it shows |
|---|---|
| `CNN_sameple.py` | A two-conv-layer CNN (`Conv → ReLU → MaxPool`, twice) followed by flatten + linear layers, trained on MNIST with `CrossEntropyLoss` and SGD. |

(The filename `CNN_sameple.py` is kept as-is. It is the exact script from the post.)

## Architecture

| Operation | Output shape (excluding batch) |
|---|---|
| Input | `1 × 28 × 28` |
| Conv1 (16 filters, 3×3, padding 1) + ReLU | `16 × 28 × 28` |
| Max Pool (2×2) | `16 × 14 × 14` |
| Conv2 (32 filters, 3×3, padding 1) + ReLU | `32 × 14 × 14` |
| Max Pool (2×2) | `32 × 7 × 7` |
| Flatten | `1568` |
| Linear + ReLU | `128` |
| Output (logits) | `10` |

Why it matters: the CNN uses **206,922** parameters versus **~270k–300k** for the plain 2/3-hidden-layer networks in blog 1, while reaching slightly better validation/test accuracy (~98.5–98.7%). The convolution layers themselves hold only ~4,800 parameters because each kernel is shared across all spatial positions.

## Setup

From the repo root (`ai-foundation-blogs/`):

```bash
pip install -r requirements.txt
```

This blog reuses the same MNIST pickle as blog 1. If you don't already have it, generate it with the downloader from blog 1:

```bash
python blog-1/download_mnist.py
```

This creates the git-ignored `data/MNIST_dataset.pkl` (~210 MB) in the layout the script expects.

## Run

The script loads `data/MNIST_dataset.pkl` relative to the current working directory, so run it from the repo root:

```bash
# from ai-foundation-blogs/
python blog-3/CNN_sameple.py
```

It trains for 30 epochs and prints train/validation loss and accuracy each epoch, then a final held-out test accuracy.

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
