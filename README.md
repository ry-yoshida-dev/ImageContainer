# ImageContainer

## Overview

`image_container` provides a unified interface for image data held as NumPy arrays, PIL images, or torch tensors, with explicit channel order handling (RGB, BGR, GRAY, HSV, LAB). It also offers binary-image analysis, DCT coefficient images, batches of images of different sizes on one device, and image file listing and streaming.

Any input normalizes to one channel order: `PILImageContainer.from_pil` turns a PIL image of any mode into RGB, compositing transparency over a background and bringing 16-bit and float images down to 8 bits by a `HighBitDepth` policy (`RAISE`, `SHIFT`, `STRETCH`); `from_input` does the same for any `ImageInput` (a PIL image or a container). Every `to_array` returns a new writable, C-contiguous array the caller owns, and array containers never change the flags of the caller's array.

HSV and LAB arrays and tensors hold the values of OpenCV (hue 0 to 179, a\* and b\* plus 128), and so does every result of `to_array`; PIL images in these modes hold the values of Pillow (hue 0 to 255, a\* and b\* as signed bytes). Colors are converted wherever an image crosses between the two. See `ChannelOrder` for the full table.

## Installation

```bash
pip install .
```

## Usage

```python
from PIL import Image

from image_container import ChannelOrder, ImageContainer

image = ImageContainer.register(
    image=Image.open("image.png"),
    channel_order=ChannelOrder.RGB,
)

array_bgr = image.to_array(ch_order=ChannelOrder.BGR)
cropped = image.crop((slice(50, 200), slice(100, 300)))
cropped.save("out/cropped.png")
```

Normalize what callers hand over, such as a model's input:

```python
from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    HighBitDepth,
    ImageInput,
    PILImageContainer,
)


def prepare(image: ImageInput) -> PILImageContainer:
    # RGBA over white, 16-bit rejected instead of clipped; an RGB PIL image passes through as is.
    return PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE)


rgb = ArrayImageContainer.from_input(image, channel_order=ChannelOrder.RGB).to_array(
    ChannelOrder.RGB
)
```

Hand images of different sizes to a model as one batch, built once per call:

```python
import torch

from image_container import ImageBatch

batch = ImageBatch.from_inputs(images, device=torch.device("cuda"))
batch.pixels  # uint8, (B, 3, Hmax, Wmax), RGB, zero-padded at the right and the bottom
batch.sizes  # int64 NumPy array, (B, 2), each row (width, height)
batch.device_sizes  # the same sizes on the device
chunk = batch[0:8]  # a view, trimmed to the largest image in it
```

List and stream image files from the command line, skipping broken ones:

```python
import sys

from image_container import ImageFormat, ImageIterator

paths = ImageIterator.find_paths(["photos/", "extra.heic"], is_recursive=False)
images = ImageIterator(
    image_format=ImageFormat.PIL,
    paths=paths,
    is_unreadable_skipped=True,
    warnings=sys.stderr,
)
for image in images:
    path = images.pending_paths.popleft()
    ...
print(f"skipped {len(images.skipped)} of {len(paths)} files", file=sys.stderr)
```
