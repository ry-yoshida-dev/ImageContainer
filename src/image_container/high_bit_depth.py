from __future__ import annotations

from enum import Enum

import numpy as np
from PIL import Image

from .types import BinaryArray, ImageArray, UInt8Image

# Modes Pillow opens images wider than 8 bits per sample as; `Image.convert` would clip them at 255.
_WIDE_INTEGER_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N"})
_FLOAT_MODE = "F"
_MAX_16_BIT = 0xFFFF
_MAX_8_BIT = 255.0
_OPAQUE = 255
_TRANSPARENCY_KEY = "transparency"


class HighBitDepth(Enum):
    """
    How images with more than 8 bits per sample are brought down to 8 bits.

    Pillow holds 16-bit grayscale in the ``I`` and ``I;16`` modes and floating-point images in mode ``F``; its own
    ``convert`` clips them at 255, which turns most 16-bit images white. Images of every other mode are left alone.
    """

    RAISE = "raise"
    """Reject them with ``ValueError``, for callers that must not guess how to scale them."""
    SHIFT = "shift"
    """
    Keep the top 8 bits of integer samples, clipped to [0, 65535] first, as ``cv2.imread`` does. Float samples have no
    bit depth to shift; they are rounded and clipped to [0, 255], NaN becoming 0.
    """
    STRETCH = "stretch"
    """
    Map the smallest finite sample to 0 and the largest to 255, so the image's own range fills 8 bits; suits depth
    maps and other measurements. NaN becomes 0, infinities the nearest end, and a constant image 0.
    """

    @staticmethod
    def is_high_bit_depth(image: Image.Image) -> bool:
        """
        Return whether an image has more than 8 bits per sample.

        Parameters
        ----------
        image : Image.Image
            Image in any mode.

        Returns
        -------
        bool
            True for the 16-bit, 32-bit integer and float modes.
        """
        return image.mode in _WIDE_INTEGER_MODES or image.mode == _FLOAT_MODE

    def to_8_bit(self, image: Image.Image) -> Image.Image:
        """
        Bring an image down to 8 bits per sample.

        The level a file declares transparent (``info["transparency"]``) becomes an alpha channel, since other levels
        may share its 8 bits.

        Parameters
        ----------
        image : Image.Image
            Image in any mode.

        Returns
        -------
        Image.Image
            ``image`` itself when it has at most 8 bits per sample, otherwise a new image: mode ``LA``
            when it has a transparent level, else mode ``L``.

        Raises
        ------
        ValueError
            If the image has more than 8 bits per sample and this is ``RAISE``.
        """
        if not HighBitDepth.is_high_bit_depth(image):
            return image
        match self:
            case HighBitDepth.RAISE:
                raise ValueError(
                    "high-bit-depth images are not accepted; scale them to 8 bits or choose "
                    + f"HighBitDepth.SHIFT or HighBitDepth.STRETCH. got mode {image.mode}"
                )
            case HighBitDepth.SHIFT:
                eight_bit = Image.fromarray(self._shifted(image))
            case HighBitDepth.STRETCH:
                eight_bit = Image.fromarray(
                    self._stretched(np.asarray(image, dtype=np.float64))
                )
        transparent_level: object = image.info.get(_TRANSPARENCY_KEY)
        if isinstance(transparent_level, int):
            levels: ImageArray = np.asarray(image)
            is_hidden: BinaryArray = np.isin(levels, transparent_level)
            alpha: UInt8Image = np.where(is_hidden, 0, _OPAQUE).astype(np.uint8)
            eight_bit.putalpha(Image.fromarray(alpha))
        return eight_bit

    @staticmethod
    def _shifted(image: Image.Image) -> UInt8Image:
        if image.mode == _FLOAT_MODE:
            values: ImageArray = np.nan_to_num(
                np.asarray(image, dtype=np.float64), nan=0.0
            )
            return np.clip(np.rint(values), 0.0, _MAX_8_BIT).astype(np.uint8)
        wide = np.clip(np.asarray(image, dtype=np.int64), 0, _MAX_16_BIT)
        return (wide >> 8).astype(np.uint8)

    @staticmethod
    def _stretched(values: ImageArray) -> UInt8Image:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros(values.shape, dtype=np.uint8)
        minimum = float(finite.min())
        value_range = float(finite.max()) - minimum
        if value_range == 0.0:
            return np.zeros(values.shape, dtype=np.uint8)
        filled = np.nan_to_num(
            values, nan=minimum, posinf=minimum + value_range, neginf=minimum
        )
        scaled = (filled - minimum) * (_MAX_8_BIT / value_range)
        return np.clip(np.rint(scaled), 0.0, _MAX_8_BIT).astype(np.uint8)
