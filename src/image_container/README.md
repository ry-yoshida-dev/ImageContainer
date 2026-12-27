# image_container

## Overview

A unified container class that keeps PIL images, BGR/RGB arrays, and torch tensors interchangeable.

## Components

| Component | Description |
|-----------|-------------|
| [types.py](./types.py) | Defines NumPy array type aliases: `UInt8Image` for uint8 pixel buffers, `ImageArray` for general processing arrays, `ImageSizes` for (width, height) rows, and `BinaryArray` for masks. |
| [ch_order.py](./ch_order.py) | Defines channel-order enums such as RGB and BGR. |
| [format.py](./format.py) | Defines the image-format enum used across the package. |
| [extention.py](./extention.py) | Defines supported file-extension enums and their suffixes for path collection. |
| [high_bit_depth.py](./high_bit_depth.py) | `HighBitDepth`: how 16-bit and float images are brought down to 8 bits (raise, shift, stretch). |
| [iterator.py](./iterator.py) | `ImageIterator`: lists image files from files and directories, and streams them as containers, skipping and recording unreadable files. |
| [skipped_image_file.py](./skipped_image_file.py) | `SkippedImageFile`: a file `ImageIterator` skipped, and why. |
| [container.py](./container.py) | Defines the base container and the factory-style registration entry point. |
| [containers/](./containers/README.md) | Contains concrete container implementations for each image format. |
| [image_size.py](./image_size.py) | `ImageSize`: the width and height of an image or video frame. |
| [image_batch.py](./image_batch.py) | `ImageBatch`: images of any sizes padded into one uint8 tensor on one device, with their true sizes on the host and the device. |
| [binary_image/](./binary_image/README.md) | Provides binary-image helpers and the dedicated binary-image container. |
| [dct_image/](./dct_image/README.md) | Provides NonBlockedDctImage, BlockedDctImage, and ZigzagDctCoefficients containers, IDCT restoration, and frequency-domain Laplacian. |
| [utils/](./utils/README.md) | Shared helpers such as spatial padding for even-sized processing. |

## Examples

```python
from image_container.format import ImageFormat
from image_container.iterator import ImageIterator

# Directory iteration (supports HEIC via pillow-heif opener registration); see ImageIterator.find_paths for files,
# non-recursive search and extension filters.
image_iterator = ImageIterator.from_dir(
    dir_path="path/to/images",
    image_format=ImageFormat.ARRAY,
)
for image_container in image_iterator:
    resized_container = image_container.resize(width=128, height=128)
```
