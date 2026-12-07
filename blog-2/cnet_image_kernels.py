from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

# Read a colored photograph
img = Image.open("blog-2/home-1.jpeg").convert("RGB")
image = np.asarray(img)

# Display the photograph and its numeric array
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
axes = axes.flatten()
kernel_vertical = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

kernel_horizontal = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

kernel_laplacian = np.array([
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
])

#output_1 = convolve2d(image, kernel, mode="same", boundary="fill")
output_1 = np.stack([
    convolve2d(image[:, :, channel], kernel_vertical,
               mode="same", boundary="fill")
    for channel in range(3)
], axis=2)

output_2 = np.stack([
    convolve2d(image[:, :, channel], kernel_horizontal,
               mode="same", boundary="fill")
    for channel in range(3)
], axis=2)

output_3 = np.stack([
    convolve2d(image[:, :, channel], kernel_laplacian,
               mode="same", boundary="fill")
    for channel in range(3)
], axis=2)

axes[0].imshow(image)
axes[0].set_title("Original Photograph")
axes[0].axis("off")

edge_strength = np.sqrt(np.sum(output_1 ** 2, axis=2))
axes[1].imshow(output_1, cmap="gray")
axes[1].set_title("Vertical Edge")
axes[1].axis("off")

edge_strength_1 = np.sqrt(np.sum(output_2 ** 2, axis=2))
axes[2].imshow(output_2, cmap="gray")
axes[2].set_title("Horizontal Edge")
axes[2].axis("off")

edge_strength_2 = np.sqrt(np.sum(output_2 ** 2, axis=2))
axes[3].imshow(output_3, cmap="gray")
axes[3].set_title("Laplacian Edge")
axes[3].axis("off")

plt.tight_layout()
plt.show()
