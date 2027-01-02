# The cycles through this module run only through TYPE_CHECKING or function-local imports.
# pyright: reportImportCycles=false
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, override

import numpy as np
import torch
from PIL import Image

from .binary_image import BinaryImage
from .ch_order import ChannelOrder
from .format import ImageFormats
from .high_bit_depth import HighBitDepth
from .types import UInt8Image

if TYPE_CHECKING:
    from .containers import ImageContainerType


@dataclass(frozen=True)
class ImageContainer[T: (UInt8Image, Image.Image, torch.Tensor)](ABC):
    """
    Base class for image containers.

    Attributes
    ----------
    value: T
        The image data (UInt8Image, Image.Image, etc.).
    channel_order: ChannelOrder
        The channel order of the image.
    """

    value: T
    channel_order: ChannelOrder

    def __post_init__(self) -> None:
        """
        Post initialize the image container.
        """
        self._validate_image()

    @abstractmethod
    def _validate_image(self) -> None:
        """
        Validate the image.
        """

    @property
    @abstractmethod
    def shape(self) -> tuple[int, int, int]:
        """
        Get the shape of the image.

        Returns
        -------
        tuple[int, int, int]: The shape(height, width, channels) of the image.
        """

    @property
    @abstractmethod
    def width(self) -> int:
        """
        Get the width of the image.

        Returns
        -------
        int: The width of the image.
        """

    @property
    @abstractmethod
    def height(self) -> int:
        """
        Get the height of the image.

        Returns
        -------
        int: The height of the image.
        """

    @property
    @abstractmethod
    def size(self) -> tuple[int, int]:
        """
        Get the size(width, height) of the image.

        Returns
        -------
        tuple[int, int]: The size(width, height) of the image.
        """

    @property
    @abstractmethod
    def ch(self) -> int:
        """
        Get the number of channels of the image.

        Returns
        -------
        int: The number of channels of the image.
        """

    @abstractmethod
    def crop(self, crop_slice: tuple[slice, slice]) -> Self:
        """
        Crop the image.

        Parameters
        ----------
        crop_slice: tuple[slice, slice]
            The slice to crop the image(y_slice, x_slice).
            example: [100:200, 300:400]

        Returns
        -------
        Self: The cropped image container.
        """

    @abstractmethod
    def to_ch_swapped_image(self, output_order: ChannelOrder) -> ImageFormats:
        """
        Get the image with the channel order swapped.

        Returns
        -------
        ImageFormats: The image with the channel order swapped.
        """

    @abstractmethod
    def to_PIL(self) -> Image.Image:
        """
        Get the PIL image(RGB ordered).

        Returns
        -------
        Image.Image: The PIL image.
        """

    @abstractmethod
    def to_array(self, ch_order: ChannelOrder = ChannelOrder.BGR) -> UInt8Image:
        """
        Get the image with the array format in the specified channel order.

        Every container returns a new array the caller owns: writable, C-contiguous and
        never sharing memory with the container, so it can be modified or handed to
        ``torch.from_numpy`` without a defensive copy.

        HSV and LAB arrays hold the values of OpenCV, whatever the container holds.

        Returns
        -------
        UInt8Image: The array image, shape (H, W, 3) or (H, W) for gray.
        """

    @abstractmethod
    def to_binary(self, threshold: int | float) -> BinaryImage:
        """
        Convert the image into a binary image using a threshold.

        Values greater than or equal to the threshold become 1, otherwise 0.
        If the input has 3 channels, it will be converted to gray first.
        """

    @override
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(shape={self.shape}, width={self.width}, height={self.height})"

    @classmethod
    @abstractmethod
    def from_path(
        cls,
        image_path: str,
        *,
        apply_exif_orientation: bool = True,
        background: tuple[int, int, int] = (255, 255, 255),
        high_bit_depth: HighBitDepth = HighBitDepth.SHIFT,
    ) -> Self:
        """
        Create an image container from an image path.

        Files are decoded by `PILImageContainer.from_path`, the same way for every container:
        transparency is composited over ``background`` and 16-bit and float images are brought
        down to 8 bits by ``high_bit_depth``.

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
            How 16-bit and float images are brought down to 8 bits.

        Returns
        -------
        Self: The image container.

        Raises
        ------
        FileNotFoundError
            If no file exists at ``image_path``.
        PIL.UnidentifiedImageError
            If the file is not an image Pillow can decode.
        ValueError
            If ``background`` is not an RGB color, or the image has a high bit depth and
            ``high_bit_depth`` is ``RAISE``.
        """

    @classmethod
    def register(
        cls, image: ImageFormats, channel_order: ChannelOrder
    ) -> ImageContainerType:
        """
        Register the image container.

        Parameters
        ----------
        image: ImageFormats
            The image to register.
        channel_order: ChannelOrder
            The channel order of the image.

        Returns
        -------
        ImageContainerType:
            The registered image container.

        Raises
        ------
        ValueError:
            If the image is not a NumPy array, PIL image, or torch tensor.
        """
        if isinstance(image, np.ndarray):
            from .containers.array import ArrayImageContainer

            return ArrayImageContainer(value=image, channel_order=channel_order)
        elif isinstance(image, Image.Image):
            from .containers.pil import PILImageContainer

            return PILImageContainer(value=image, channel_order=channel_order)
        # Untyped callers can pass anything, so keep the runtime guard the types make look redundant.
        elif isinstance(image, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance]
            from .containers.tensor import TensorImageContainer

            return TensorImageContainer(value=image, channel_order=channel_order)
        else:
            raise ValueError(f"Unsupported image type: {type(image).__name__}")  # pyright: ignore[reportUnreachable]

    @abstractmethod
    def save(self, save_path: str) -> None:
        """
        Save the image to a path.

        Parameters
        ----------
        save_path: str
            The path to save the image.
        """
