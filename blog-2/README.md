# Blog 2 — Convolutions

Code for the post: [Convolutions](https://scalability.hashnode.dev/convolutions)

The post builds intuition for the convolution operation: the 1-D trade-exhibition/moving-average examples, why FFT convolution is faster than the naive `O(N²)` loop, and how 2-D kernels (filters) are applied to images as the building block of CNNs.

## Files

| File | What it shows |
|---|---|
| `cnet_kernels.py` | Applies vertical and horizontal edge kernels to a single 28×28 grayscale digit (`4`). The digit is embedded in the script, so it runs without any data file. |
| `cnet_image_kernels.py` | Applies vertical-edge, horizontal-edge, and Laplacian kernels to a colour photo (`home-1.jpeg`), running the convolution on each RGB channel and stacking the result. |
| `home-1.jpeg` | Input photograph used by `cnet_image_kernels.py`. |

Both scripts use `scipy.signal.convolve2d` to apply the kernels and matplotlib to show the original image next to the feature maps.

## Setup

From the repo root (`ai-foundation-blogs/`):

```bash
pip install -r requirements.txt
```

This blog only needs `numpy`, `scipy`, `pillow`, and `matplotlib` (all included in the repo's `requirements.txt`).

## Run

The grayscale digit example is self-contained:

```bash
python blog-2/cnet_kernels.py
```

The colour-photo example opens `blog-2/home-1.jpeg` with a path relative to the current working directory, so run it from the repo root:

```bash
# from ai-foundation-blogs/
python blog-2/cnet_image_kernels.py
```

Both scripts open matplotlib windows and show the original image alongside the filtered (edge) output. Use `plt.show()` to inspect each result.

## Notes

- The kernels used are the classic 3×3 edge detectors from the post:

  ```text
  Vertical edge        Horizontal edge        Laplacian
  [-1,  0,  1]         [-1, -2, -1]           [ 0, -1,  0]
  [-2,  0,  2]         [ 0,  0,  0]           [-1,  4, -1]
  [-1,  0,  1]         [ 1,  2,  1]           [ 0, -1,  0]
  ```

- For larger inputs, the post shows `scipy.signal.fftconvolve` is dramatically faster than `numpy.convolve` — same result, `O(N log N)` instead of `O(N²)`.
