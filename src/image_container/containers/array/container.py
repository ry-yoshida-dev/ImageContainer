# The cycles through this module run only through TYPE_CHECKING or function-local imports.
# pyright: reportImportCycles=false
from __future__ import annotations

import os
from typing import override

import cv2
import numpy as np

from ...ch_order import ChannelOrder
from ...container import ImageContainer
from ...format import ImageFormat
from ...types import UInt8Image
from ..pil import PILImageContainer
from .mixin import (
    ArrayFilterMixin,
    ArrayGeometryMixin,
    ArrayProcessMixin,
    ArrayStatsMixin,
)
from .mixin.hash import ArrayHashMixin
from .protocols import SupportsArrayHash


class ArrayImageContainer(
    ArrayGeometryMixin,
    ArrayHashMixin,
    ArrayStatsMixin,
    ArrayProcessMixin,
    ArrayFilterMixin,
    ImageContainer[UInt8Image],
    SupportsArrayHash,
):
    """
    Container class for numpy arrays.

    Attributes
    ----------
    value: UInt8Image
        The numpy array.
    channel_order: ChannelOrder
        The channel order of the image.
    """

    def __post_init__(self) -> None:
        """
        Post initialize the array image container.
        """
        super().__post_init__()
        self.value.setflags(write=False)

    @property
    def format(self) -> ImageFormat:
        """The image format (ARRAY)."""
        return ImageFormat.ARRAY

    @override
    def _validate_image(self) -> None:
        """
        Validate the image.

        Parameters
        ----------
        image: UInt8Image
            The image to validate.
        channel_order: ChannelOrder
            The channel order of the image.

        Returns
        -------
        ArrayImageContainer: The cropped image container.

        Raises
        ------
        ValueError:
            If the image is not a 3D numpy array.
            If the image is not a 2D numpy array.
            If the image has the wrong number of channels.
        """
        if self.channel_order.is_3ch:
            if self.value.ndim != 3:
                raise ValueError(f"Image must have 3 dimensions. Got {self.value.ndim}")
            if self.value.shape[2] != 3:
                raise ValueError(
                    f"Image must have 3 channels. Got {self.value.shape[2]}"
                )
        if self.channel_order.is_1ch:
            if self.value.ndim != 2:
                raise ValueError(f"Image must have 2 dimensions. Got {self.value.ndim}")
        if self.value.dtype != np.uint8:
            raise ValueError(f"Image must have uint8 dtype. Got {self.value.dtype}")

    @override
    def save(self, save_path: str) -> None:
        """
        Save with cv2.imwrite.

        Parameters
        ----------
        save_path: str
            Output path.
        """
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        if self.channel_order.is_1ch:
            to_write = self.value
        else:
            to_write = self.to_array(ChannelOrder.BGR)
        if not cv2.imwrite(save_path, to_write):
            raise OSError(f"Failed to write image to {save_path}")

    @override
    def crop(self, crop_slice: tuple[slice, slice]) -> ArrayImageContainer:
        """
        Crop the image.

        Parameters
        ----------
        crop_slice: tuple[slice, slice]
            The slice to crop the image(y_slice, x_slice).
            example: (slice(100, 200), slice(300, 400))
        """
        return ArrayImageContainer(
            value=self.value[crop_slice], channel_order=self.channel_order
        )

    @override
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(shape={self.shape}, width={self.width}, height={self.height}, channel_order={self.channel_order})"

    @classmethod
    @override
    def from_path(
        cls,
        image_path: str,
        *,
        apply_exif_orientation: bool = True,
    ) -> ArrayImageContainer:
        """
        Create an array image container from an image path.

        Decoded by `PILImageContainer.from_path` and converted to BGR.

        Parameters
        ----------
        image_path: str
            The path to the image.
        apply_exif_orientation: bool
            Whether the pixels are turned upright by the Exif ``Orientation`` tag, as image
            viewers show them; False keeps them as stored in the file. HEIF/HEIC files are
            always upright, since libheif applies their transforms on decode.

        Raises
        ------
        FileNotFoundError
            If no file exists at ``image_path``.
        PIL.UnidentifiedImageError
            If the file is not an image Pillow can decode.

        Returns
        -------
        ArrayImageContainer: The array image container.
        """
        decoded = PILImageContainer.from_path(
            image_path, apply_exif_orientation=apply_exif_orientation
        )
        return cls(
            value=decoded.to_array(ChannelOrder.BGR), channel_order=ChannelOrder.BGR
        )
