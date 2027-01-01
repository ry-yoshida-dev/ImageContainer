# tests

## Overview

Pytest suite for `image_container`.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](./conftest.py) | Shared fixtures (random generator, sample images). |
| [test_image_container.py](./test_image_container.py) | `ImageContainer.register` and base container behavior. |
| [test_array_container.py](./test_array_container.py) | `ArrayImageContainer`. |
| [test_pil_container.py](./test_pil_container.py) | `PILImageContainer`. |
| [test_tensor_container.py](./test_tensor_container.py) | `TensorImageContainer`. |
| [test_binary_image.py](./test_binary_image.py) | `BinaryImage` and connected components. |
| [test_dct_image.py](./test_dct_image.py) | DCT coefficient containers. |
| [test_ch_order.py](./test_ch_order.py) | `ChannelOrder`. |
| [test_color_conversions.py](./test_color_conversions.py) | Known colors through every pair of channel orders, for array, tensor and PIL containers, and between them. |
| [test_measurements.py](./test_measurements.py) | Statistics, histograms, gradients, equalization and hashes of small images with known answers. |
| [test_format.py](./test_format.py) | `ImageFormat`. |
| [test_extension.py](./test_extension.py) | File-extension enums. |
| [test_iterator.py](./test_iterator.py) | `ImageIterator`. |
| [test_from_path.py](./test_from_path.py) | How `from_path` of every container reads files: Exif orientation and HEIF. |
| [test_from_pil.py](./test_from_pil.py) | `from_pil` and `from_input`: transparency, backgrounds, high-bit-depth policies, conversion from containers. |
| [test_array_ownership.py](./test_array_ownership.py) | Array containers leave the caller's array writable; `to_array` returns owned, writable, contiguous arrays. |
| [test_image_files.py](./test_image_files.py) | `ImageIterator.find_paths` and streaming: recursion, extension filters, HEIC, skipping and recording unreadable files. |
| [test_image_batch.py](./test_image_batch.py) | `ImageBatch` on every device present: constructors, sizes, sub-batches, padding mask. |
| [test_padding.py](./test_padding.py) | Padding utilities. |
