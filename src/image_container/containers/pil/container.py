from __future__ import annotations

import os
from typing import TYPE_CHECKING, override

import numpy as np
from PIL import Image, ImageOps

# pillow_heif annotates register_heif_opener(**kwargs) without a type for kwargs.
from pillow_heif import register_heif_opener  # pyright: ignore[reportUnknownVariableType]

from ...ch_order import ChannelOrder
from ...container import ImageContainer
from ...format import ImageFormat
from ...high_bit_depth import HighBitDepth
from .mixin.geometry import PILGeometryMixin
from .mixin.stats import PILStatsMixin
from .protocol import SupportsPILGeometry

if TYPE_CHECKING:
    from .. import ImageInput

register_heif_opener()

_OPAQUE = 255

WHITE: tuple[int, int, int] = (255, 255, 255)
"""Background transparent pixels are composited over by default."""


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
        The PIL image. In mode HSV or LAB it holds the values of Pillow.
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
            Selects the pixels the same slices of an array do, also with negative
            bounds, bounds past the border and steps.

        Returns
        -------
        PILImageContainer: The cropped image container.
        """
        rows = range(self.height)[crop_slice[0]]
        columns = range(self.width)[crop_slice[1]]
        if not rows or not columns:
            cropped = Image.new(self.value.mode, (len(columns), len(rows)))
        elif rows.step == columns.step == 1:
            cropped = self.value.crop(
                (columns.start, rows.start, columns.stop, rows.stop)
            )
        else:
            cropped = Image.fromarray(
                np.asarray(self.value)[crop_slice], mode=self.value.mode
            )
        return PILImageContainer(value=cropped, channel_order=self.channel_order)

    @classmethod
    @override
    def from_path(
        cls,
        image_path: str,
        *,
        apply_exif_orientation: bool = True,
        background: tuple[int, int, int] = WHITE,
        high_bit_depth: HighBitDepth = HighBitDepth.SHIFT,
    ) -> PILImageContainer:
        """
        Create a PIL image container from an image path.

        The one place files are decoded: every format Pillow opens, HEIF/HEIC included
        through ``pillow-heif``, loaded into memory and turned into RGB by
        :meth:`from_pil`. The other containers read files through it and convert.

        Parameters
        ----------
        image_path: str
            The path to the image.
        apply_exif_orientation: bool
            Whether the pixels are turned upright by the Exif ``Orientation`` tag, as image
            viewers show them; False keeps them as stored in the file. HEIF/HEIC files are
            always upright, since libheif applies their transforms on decode.
        background: tuple[int, int, int]
            RGB color transparent pixels are composited over.
        high_bit_depth: HighBitDepth
            How 16-bit and float images are brought down to 8 bits; by default the top
            8 bits are kept, as ``cv2.imread`` does.

        Returns
        -------
        PILImageContainer: The RGB PIL image container.

        Raises
        ------
        FileNotFoundError
            If no file exists at ``image_path``.
        PIL.UnidentifiedImageError
            If the file is not an image Pillow can decode.
        ValueError
            If ``background`` is not an RGB color, the image has a high bit depth and
            ``high_bit_depth`` is ``RAISE``, or Pillow cannot convert its mode to RGB.
        """
        with Image.open(image_path) as image:
            oriented = (
                ImageOps.exif_transpose(image) if apply_exif_orientation else image
            )
            # Converting inside the block loads the pixels before the file closes.
            return cls.from_pil(
                oriented if oriented is not image else image.copy(),
                background=background,
                high_bit_depth=high_bit_depth,
            )

    @classmethod
    def from_pil(
        cls,
        image: Image.Image,
        *,
        background: tuple[int, int, int] = WHITE,
        high_bit_depth: HighBitDepth = HighBitDepth.SHIFT,
    ) -> PILImageContainer:
        """
        Create an RGB container from a PIL image of any mode.

        Transparency, whether an alpha channel (``RGBA``, ``LA``, ``PA``) or a
        transparent palette or color entry, is composited over ``background``, so the
        arbitrary colors under fully transparent pixels never show. 16-bit and float
        images are brought down to 8 bits by ``high_bit_depth`` instead of being
        clipped at 255 as Pillow's ``convert`` would. Every other mode is converted
        by Pillow.

        Parameters
        ----------
        image: Image.Image
            The image, in any mode Pillow can convert to RGB.
        background: tuple[int, int, int]
            RGB color transparent pixels are composited over.
        high_bit_depth: HighBitDepth
            How 16-bit and float images are brought down to 8 bits.

        Returns
        -------
        PILImageContainer: An RGB container; it holds ``image`` itself, not a copy,
        when ``image`` already is RGB without transparency.

        Raises
        ------
        ValueError
            If ``background`` is not three integers in [0, 255], the image has a high
            bit depth and ``high_bit_depth`` is ``RAISE``, or Pillow cannot convert its
            mode to RGB.
        """
        if len(background) != 3 or not all(0 <= value <= 255 for value in background):
            raise ValueError(
                f"background must be three integers in [0, 255]. got {background}"
            )
        eight_bit = high_bit_depth.to_8_bit(image)
        if eight_bit.mode == "La":
            # Pillow converts premultiplied gray to nothing but LA.
            eight_bit = eight_bit.convert("LA")
        rgb_mode = ChannelOrder.RGB.pil_mode
        if eight_bit.has_transparency_data:
            rgba = eight_bit.convert("RGBA")
            backdrop = Image.new("RGBA", rgba.size, (*background, _OPAQUE))
            rgb = Image.alpha_composite(backdrop, rgba).convert(rgb_mode)
        elif eight_bit.mode == rgb_mode:
            rgb = eight_bit
        else:
            rgb = eight_bit.convert(rgb_mode)
        return cls(value=rgb, channel_order=ChannelOrder.RGB)

    @classmethod
    def from_input(
        cls,
        image: ImageInput,
        *,
        background: tuple[int, int, int] = WHITE,
        high_bit_depth: HighBitDepth = HighBitDepth.SHIFT,
    ) -> PILImageContainer:
        """
        Create an RGB container from a PIL image of any mode or a container of any channel order.

        Parameters
        ----------
        image: ImageInput
            A PIL image, converted by :meth:`from_pil`, or an image container,
            converted from its channel order.
        background: tuple[int, int, int]
            RGB color transparent pixels of a PIL image are composited over.
        high_bit_depth: HighBitDepth
            How 16-bit and float PIL images are brought down to 8 bits.

        Returns
        -------
        PILImageContainer: An RGB container; ``image`` itself when it already is an
        RGB PIL container.

        Raises
        ------
        ValueError
            As :meth:`from_pil` for PIL images.
        """
        if isinstance(image, Image.Image):
            return cls.from_pil(
                image, background=background, high_bit_depth=high_bit_depth
            )
        if (
            isinstance(image, PILImageContainer)
            and image.channel_order == ChannelOrder.RGB
        ):
            return image
        return cls(
            value=Image.fromarray(image.to_array(ChannelOrder.RGB)),
            channel_order=ChannelOrder.RGB,
        )
