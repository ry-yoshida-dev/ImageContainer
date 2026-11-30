from __future__ import annotations

import os
from typing import cast, override

import numpy as np
from PIL import Image, ImageOps

# pillow_heif annotates register_heif_opener(**kwargs) without a type for kwargs.
from pillow_heif import register_heif_opener  # pyright: ignore[reportUnknownVariableType]

from ...ch_order import ChannelOrder
from ...container import ImageContainer
from ...format import ImageFormat
from .mixin.geometry import PILGeometryMixin
from .mixin.stats import PILStatsMixin
from .protocol import SupportsPILGeometry

register_heif_opener()

# Modes Pillow opens 16-bit grayscale files as; `convert` would clip them at 255.
_WIDE_INT_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N"}


def _to_rgb(image: Image.Image) -> Image.Image:
    """
    Convert an image to 8-bit RGB, scaling wide integer grayscale down as OpenCV does.

    Parameters
    ----------
    image: Image.Image
        The decoded image, in any mode.

    Returns
    -------
    Image.Image: The image in RGB mode.
    """
    if image.mode in _WIDE_INT_MODES:
        wide = np.clip(np.asarray(image, dtype=np.int64), 0, 0xFFFF)
        image = Image.fromarray((wide >> 8).astype(np.uint8))
    return image.convert(ChannelOrder.RGB.pil_mode)


class PILImageContainer(
    PILGeometryMixin,
    PILStatsMixin,
    ImageContainer[Image.Image],
    SupportsPILGeometry,
):
    """
    Container class for PIL images.

    Attributes
    ----------
    value: Image.Image
        The PIL image.
    channel_order: ChannelOrder
        The channel order of the image.
    """

    @override
    def _validate_image(self) -> None:
        expected = self.channel_order.pil_mode
        if self.value.mode != expected:
            raise ValueError(
                f"channel_order={self.channel_order} expects image.mode={expected!r}, "
                + f"got {self.value.mode!r}"
            )

    @property
    def format(self) -> ImageFormat:
        """The image format (PIL)."""
        return ImageFormat.PIL

    @override
    def save(self, save_path: str) -> None:
        """
        Save the image to a path.

        Parameters
        ----------
        save_path: str
            The path to save the image.
        """
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        self.value.save(save_path)

    @override
    def crop(self, crop_slice: tuple[slice, slice]) -> PILImageContainer:
        """
        Crop the image.

        Parameters
        ----------
        crop_slice: tuple[slice, slice]
            The slice to crop the image(y_slice, x_slice).
            example: [100:200, 300:400]

        Returns
        -------
        PILImageContainer: The cropped image container.
        """
        y_slice, x_slice = crop_slice
        # slice bounds are typed Any; for an image crop they are int | None.
        left = cast(int | None, x_slice.start) or 0
        upper = cast(int | None, y_slice.start) or 0
        right = cast(int | None, x_slice.stop) or self.value.width
        lower = cast(int | None, y_slice.stop) or self.value.height

        cropped_image = self.value.crop((left, upper, right, lower))
        return PILImageContainer(value=cropped_image, channel_order=self.channel_order)

    @classmethod
    @override
    def from_path(
        cls,
        image_path: str,
        *,
        apply_exif_orientation: bool = True,
    ) -> PILImageContainer:
        """
        Create a PIL image container from an image path.

        The one place files are decoded: every format Pillow opens, HEIF/HEIC included
        through ``pillow-heif``, loaded into memory as RGB. The other containers read
        files through it and convert. 16-bit grayscale is scaled to 8 bits, as
        ``cv2.imread`` does.

        Parameters
        ----------
        image_path: str
            The path to the image.
        apply_exif_orientation: bool
            Whether the pixels are turned upright by the Exif ``Orientation`` tag, as image
            viewers show them; False keeps them as stored in the file. HEIF/HEIC files are
            always upright, since libheif applies their transforms on decode.

        Returns
        -------
        PILImageContainer: The PIL image container.

        Raises
        ------
        FileNotFoundError
            If no file exists at ``image_path``.
        PIL.UnidentifiedImageError
            If the file is not an image Pillow can decode.
        """
        with Image.open(image_path) as image:
            oriented = (
                ImageOps.exif_transpose(image) if apply_exif_orientation else image
            )
            rgb = _to_rgb(oriented)
        return cls(value=rgb, channel_order=ChannelOrder.RGB)
