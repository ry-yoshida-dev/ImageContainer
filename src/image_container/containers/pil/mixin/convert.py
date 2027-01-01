from __future__ import annotations

import numpy as np
from PIL import Image

from ....binary_image import BinaryImage
from ....ch_order import ChannelOrder
from ....types import UInt8Image


class PILConvertMixin:
    """Convert the held PIL image.

    - NumPy
    - BinaryImage
    - PIL with reordered channels
    """

    # Provided by the dataclass that mixes this class in.
    value: Image.Image  # pyright: ignore[reportUninitializedInstanceVariable]
    channel_order: ChannelOrder  # pyright: ignore[reportUninitializedInstanceVariable]

    def to_gray(self) -> Image.Image:
        """
        Pillow image in mode L (grayscale / luminance).

        Same visual gray as to_array(ChannelOrder.GRAY) after ndarray conversion.
        """
        return self._without_lab().convert(ChannelOrder.GRAY.pil_mode)

    def to_3ch(self) -> Image.Image:
        """
        Pillow image in the 3-channel mode for this container's channel_order.

        The mode is the RGB triplet storage, HSV, or LAB.

        A gray container is promoted to RGB (triplets replicate luminance).
        """
        match self.channel_order:
            case ChannelOrder.GRAY | ChannelOrder.RGB | ChannelOrder.BGR:
                return self.value.convert(ChannelOrder.RGB.pil_mode)
            case ChannelOrder.HSV:
                return self.value.convert(ChannelOrder.HSV.pil_mode)
            case ChannelOrder.LAB:
                return self.value.convert(ChannelOrder.LAB.pil_mode)

    def to_rgb_image(self) -> Image.Image:
        """
        Pillow RGB image (triplet storage).

        Use when the operation needs RGB pixels regardless of whether the
        container's semantic order is RGB or BGR (both use RGB storage).
        Converts from the current mode as needed (including HSV / LAB to RGB).
        """
        return self.value.convert(ChannelOrder.RGB.pil_mode)

    def to_hsv_image(self) -> Image.Image:
        """Pillow HSV image, with the values of Pillow."""
        return self._without_lab().convert(ChannelOrder.HSV.pil_mode)

    def to_lab_image(self) -> Image.Image:
        """Pillow LAB image, with the values of Pillow."""
        return self.value.convert(ChannelOrder.LAB.pil_mode)

    def _without_lab(self) -> Image.Image:
        # Pillow converts LAB to nothing but RGB.
        if self.channel_order == ChannelOrder.LAB:
            return self.to_rgb_image()
        return self.value

    def to_PIL(self) -> Image.Image:
        """
        Get the PIL image.

        Returns
        -------
        Image.Image: The PIL image.
        """
        return self.value

    def to_array(self, ch_order: ChannelOrder = ChannelOrder.BGR) -> UInt8Image:
        """
        Get the array image.

        HSV and LAB arrays hold the values of OpenCV, also when the image holds those of
        Pillow: every color crosses between the two through RGB, as described in
        `ChannelOrder`.

        Returns
        -------
        UInt8Image: A new writable, C-contiguous array the caller owns.

        Raises
        ------
        ValueError:
            If the channel order is not supported.
        """
        if ch_order == ChannelOrder.GRAY:
            return np.array(self.to_gray(), dtype=np.uint8, order="C")
        # np.asarray of a PIL image is a read-only view of its bytes; np.array copies into a writable buffer.
        rgb: UInt8Image = np.array(self.to_rgb_image(), dtype=np.uint8, order="C")
        match ch_order:
            case ChannelOrder.RGB:
                return rgb
            case ChannelOrder.BGR:
                return np.array(rgb[..., ::-1], dtype=np.uint8, order="C")
            case ChannelOrder.HSV | ChannelOrder.LAB:
                return ch_order.cv2_array_converter(ChannelOrder.RGB)(rgb)

    def to_binary(self, threshold: int | float) -> BinaryImage:
        """
        Convert the image into a binary image using a threshold.

        Values greater than or equal to the threshold become 1, otherwise 0.
        If the input has 3 channels, it will be converted to gray first.
        """
        gray = np.asarray(self.to_gray())
        return BinaryImage(value=(gray >= threshold))

    def to_ch_swapped_image(self, output_order: ChannelOrder) -> Image.Image:
        """
        Get the channel swapped image.

        Parameters
        ----------
        output_order: ChannelOrder
            The output channel order to get the image.
        """
        if self.channel_order == output_order:
            return self.value.copy()

        match output_order:
            case ChannelOrder.RGB | ChannelOrder.BGR:
                return self.to_rgb_image()
            case ChannelOrder.GRAY:
                return self.to_gray()
            case ChannelOrder.HSV:
                return self.to_hsv_image()
            case ChannelOrder.LAB:
                return self.to_lab_image()
