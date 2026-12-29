# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.5.2] - 2026-12-29

### Fixed

- The transparent level of a 16-bit grayscale PNG is composited over `background`, as that of an 8-bit one is. Its
  hidden color, often black, showed instead. `HighBitDepth.SHIFT` and `STRETCH` return a mode `LA` image from
  `to_8_bit` when the image has a transparent level, in place of dropping it.

## [0.5.1] - 2026-12-29

### Fixed

- `ImageIterator.check_distinct_stems` rejects stems that differ only in case or Unicode normalization, such as `A.jpg`
  and `a.png`. Their outputs are one file on the default file systems of macOS and Windows, so one was lost.
- `ImageIterator` with `is_unreadable_skipped` skips every file that fails to load. Damaged TIFF and WebP files, for which
  Pillow raises `TypeError` or `SyntaxError`, ended the iteration.
- `PILImageContainer.from_pil` takes images of mode `La`, gray with premultiplied alpha.

## [0.5.0] - 2026-12-28

### Changed

- `SkippedImageFile` is in `utils/` instead of the package root. `from image_container import SkippedImageFile` is
  unchanged.
- **Breaking:** the misspelled file-extension enum and its module are renamed. Members and values are unchanged.

  | Before | After |
  |---|---|
  | `Extention` | `ImageExtension` |
  | `image_container.extention` | `image_container.extension` |
  | `image_container.iterator.ALL_EXTENTIONS` | `image_container.iterator.ALL_EXTENSIONS` |

## [0.4.0] - 2026-12-27

### Removed

- **Breaking:** `ImageSize`, added in 0.3.0. It holds no pixels and is a package of its own: `from image_size import
  ImageSize`, of [ImageSize](https://github.com/ry-yoshida-dev/ImageSize), with the same fields and `from_image`.

## [0.3.0] - 2026-12-27

### Added

- `ImageSize`: the width and height of an image or video frame in pixels, checked to be positive.
- `ImageIterator.check_distinct_stems(paths)` rejects image files whose outputs, named after their stems, would
  overwrite each other.

### Fixed

- Palette images whose palette itself holds alpha, such as those of `Image.quantize` on an RGBA image, are composited
  over the background; the colors under their transparent pixels showed.

### Changed

- Pillow 10.1 or newer is required.

## [0.2.0] - 2026-12-27

### Added

- `ImageBatch`: images of any sizes in one padded `uint8` tensor of shape (B, 3, Hmax, Wmax) on one device, with
  their (width, height) sizes as one `int64` array on the host and, through `device_sizes`, on the device. Built by
  `from_inputs`, `from_tensor` (without copying) and `from_tensors`; uploads to CUDA go through pinned memory without
  making the host wait.
- `ImageSizes`, the array type of the sizes.

## [0.1.0] - 2026-12-26

### Added

- `PILImageContainer.from_pil(image, *, background=..., high_bit_depth=...)` turns a PIL image of any mode into an
  RGB container: transparency (alpha channels and transparent palette or color entries) is composited over
  `background` (white by default), and images wider than 8 bits are handled by `high_bit_depth`.
- `HighBitDepth`: `RAISE` rejects 16-bit and float images, `SHIFT` keeps the top 8 bits of 16-bit samples as
  `cv2.imread` does (float samples clipped to [0, 255]), and `STRETCH` maps the image's finite range onto 8 bits.
- `ImageInput`, the union of a PIL image and any container, and `PILImageContainer.from_input` /
  `ArrayImageContainer.from_input(image, *, channel_order=...)` to bring any input to one channel order, returning
  the input itself when it already is in it.
- `from_path` of every container takes `background` and `high_bit_depth`.
- `ImageIterator.find_paths(paths, *, is_recursive=..., extensions=...)` expands files and directories into image
  paths, and `ImageIterator` takes `is_exif_orientation_applied`, `background`, `high_bit_depth`,
  `is_unreadable_skipped` and `warnings`, records skipped files in `skipped` (`SkippedImageFile`) and queues the
  paths of yielded images in `pending_paths`.
- `Extention.HEIF` and `Extention.suffix`; `Extention` is exported from the package.

### Changed

- `from_path` composites transparency over white instead of dropping the alpha channel, so colors under fully
  transparent pixels no longer show.
- `ArrayImageContainer` holds a read-only view of the given array instead of making the caller's array read-only.
- `PILImageContainer.to_array` returns a new writable, C-contiguous array for every channel order (it returned a
  read-only array, and for BGR a non-contiguous one). Every container's `to_array` now documents this guarantee.
