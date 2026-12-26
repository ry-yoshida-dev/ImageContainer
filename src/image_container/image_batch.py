from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, overload, override

import numpy as np
import torch
from PIL import Image

from .ch_order import ChannelOrder
from .containers import PILImageContainer, TensorImageContainer
from .containers.pil.container import WHITE
from .high_bit_depth import HighBitDepth
from .types import ImageSizes

if TYPE_CHECKING:
    from .containers import ImageInput


@dataclass(frozen=True, eq=False, repr=False)
class ImageBatch:
    """
    Images of any sizes in one tensor on one device, with their true sizes.

    Image ``i`` fills the top-left ``sizes[i]`` pixels of ``pixels[i]``; the constructors fill
    the rest with zeros. Build a batch once per call and pass it on: sizes are known on the
    host without waiting for the device, and :attr:`device_sizes` holds them on the device.

    Attributes
    ----------
    pixels: torch.Tensor
        ``uint8`` pixels, shape (B, 3, Hmax, Wmax). It may be a non-contiguous view, so use
        ``reshape`` rather than ``view``, and it may share memory with the tensors the batch
        was built from.
    sizes: ImageSizes
        Size of each image as (width, height), the order of ``PIL.Image.size`` and
        ``ImageContainer.size``, ``int64`` of shape (B, 2), on the host. The batch keeps a
        read-only copy.
    channel_order: ChannelOrder
        Order of the three channels of every image.

    Raises
    ------
    ValueError
        If ``pixels`` is not ``uint8`` of shape (B, 3, H, W), ``sizes`` is not one positive
        integer (width, height) per image within ``pixels``, or ``channel_order`` does not
        have three channels.

    Notes
    -----
    Padding costs memory: a batch takes ``3 * B * Hmax * Wmax`` bytes whatever the sizes of
    the smaller images, so one 6000 x 4000 image among fifteen 640 x 480 ones takes 1.15 GB
    instead of 86 MB. Images of very different sizes are better batched by similar size.
    """

    pixels: torch.Tensor
    sizes: ImageSizes
    channel_order: ChannelOrder

    def __post_init__(self) -> None:
        """Validate the batch and keep a read-only copy of the sizes."""
        shape = tuple(self.pixels.shape)
        if len(shape) != 4 or shape[1] != 3 or self.pixels.dtype != torch.uint8:
            raise ValueError(
                f"pixels must be uint8 of shape (B, 3, H, W). got {self.pixels.dtype} of shape {shape}"
            )
        if not self.channel_order.is_3ch:
            raise ValueError(
                f"channel_order must have three channels. got {self.channel_order}"
            )
        if self.sizes.shape != (shape[0], 2) or not np.issubdtype(
            self.sizes.dtype, np.integer
        ):
            raise ValueError(
                f"sizes must be integers of shape ({shape[0]}, 2). got {self.sizes.dtype} of shape {self.sizes.shape}"
            )
        if np.any(self.sizes <= 0) or np.any(self.sizes > (shape[3], shape[2])):
            raise ValueError(
                f"sizes must be (width, height) from 1 to {(shape[3], shape[2])}. got {self.sizes.tolist()}"
            )
        sizes: ImageSizes = np.array(self.sizes, dtype=np.int64)
        sizes.flags.writeable = False
        object.__setattr__(self, "sizes", sizes)

    @classmethod
    def from_inputs(
        cls,
        images: Sequence[ImageInput],
        *,
        channel_order: ChannelOrder = ChannelOrder.RGB,
        device: torch.device | None = None,
        background: tuple[int, int, int] = WHITE,
        high_bit_depth: HighBitDepth = HighBitDepth.SHIFT,
    ) -> ImageBatch:
        """
        Create a batch from PIL images of any mode and containers of any channel order.

        Tensor containers stay off the host, except for channel orders only OpenCV converts.

        Parameters
        ----------
        images: Sequence[ImageInput]
            The images, of any sizes.
        channel_order: ChannelOrder
            Three-channel order every image is converted to.
        device: torch.device | None
            Device of the batch; None takes the one the images share, which is the CPU for
            everything but tensor containers.
        background: tuple[int, int, int]
            RGB color transparent pixels of PIL images are composited over.
        high_bit_depth: HighBitDepth
            How 16-bit and float PIL images are brought down to 8 bits.

        Returns
        -------
        ImageBatch: The batch, in input order; without images, an empty one.

        Raises
        ------
        ValueError
            As `PILImageContainer.from_pil` for PIL images, and as :meth:`from_tensors`.
        """
        if not channel_order.is_3ch:
            raise ValueError(
                f"channel_order must have three channels. got {channel_order}"
            )
        tensors: list[torch.Tensor] = []
        for image in images:
            if isinstance(image, TensorImageContainer):
                tensors.append(image.to_ch_swapped_image(channel_order))
                continue
            container = (
                PILImageContainer.from_pil(
                    image, background=background, high_bit_depth=high_bit_depth
                )
                if isinstance(image, Image.Image)
                else image
            )
            array = container.to_array(channel_order)
            tensors.append(torch.as_tensor(array).permute(2, 0, 1))
        return cls.from_tensors(tensors, channel_order=channel_order, device=device)

    @classmethod
    def from_tensor(
        cls,
        pixels: torch.Tensor,
        *,
        channel_order: ChannelOrder = ChannelOrder.RGB,
        device: torch.device | None = None,
    ) -> ImageBatch:
        """
        Create a batch from images of one size, without copying them on their own device.

        Parameters
        ----------
        pixels: torch.Tensor
            ``uint8`` images, shape (B, 3, H, W).
        channel_order: ChannelOrder
            Channel order of the images.
        device: torch.device | None
            Device of the batch; None keeps the images where they are.

        Returns
        -------
        ImageBatch: The batch, sharing the memory of ``pixels`` when already on ``device``.

        Raises
        ------
        ValueError
            If ``pixels`` is not ``uint8`` of shape (B, 3, H, W), or ``channel_order`` does
            not have three channels.

        Notes
        -----
        A CPU tensor the caller pinned is copied to CUDA from its own memory while the host
        goes on, so it must not be overwritten before the copy has run.
        """
        if pixels.ndim != 4:
            raise ValueError(
                f"pixels must have shape (B, 3, H, W). got {tuple(pixels.shape)}"
            )
        count, _, height, width = pixels.shape
        return cls(
            pixels=pixels if device is None else cls._move(pixels, device),
            sizes=np.full((count, 2), (width, height), dtype=np.int64),
            channel_order=channel_order,
        )

    @classmethod
    def from_tensors(
        cls,
        images: Sequence[torch.Tensor],
        *,
        channel_order: ChannelOrder = ChannelOrder.RGB,
        device: torch.device | None = None,
    ) -> ImageBatch:
        """
        Create a batch from images of any sizes, padding each at the right and the bottom.

        Images on the CPU are padded there and uploaded in one copy, through pinned memory
        and without making the host wait on CUDA. One image alone is not copied on its own
        device; see the note of :meth:`from_tensor`.

        Parameters
        ----------
        images: Sequence[torch.Tensor]
            ``uint8`` images, each of shape (3, H, W).
        channel_order: ChannelOrder
            Channel order of the images.
        device: torch.device | None
            Device of the batch; None takes the one the images share, or the CPU without
            images.

        Returns
        -------
        ImageBatch: The batch, in input order; without images, an empty one.

        Raises
        ------
        ValueError
            If an image is not ``uint8`` of shape (3, H, W) with positive H and W, the images
            are on several devices and ``device`` is None, or ``channel_order`` does not have
            three channels.
        """
        for image in images:
            if (
                image.ndim != 3
                or image.shape[0] != 3
                or image.numel() == 0
                or image.dtype != torch.uint8
            ):
                raise ValueError(
                    f"images must be uint8 of shape (3, H, W). got {image.dtype} of shape {tuple(image.shape)}"
                )
        sources = {image.device for image in images}
        if device is None:
            if len(sources) > 1:
                raise ValueError(
                    f"device is needed for images on several devices. got {sorted(map(str, sources))}"
                )
            device = next(iter(sources), torch.device("cpu"))
        sizes: ImageSizes = np.array(
            [(image.shape[2], image.shape[1]) for image in images], dtype=np.int64
        ).reshape(-1, 2)
        width, height = cls._extent(sizes)
        if len(images) == 1:
            return cls.from_tensor(
                images[0][None], channel_order=channel_order, device=device
            )
        is_on_host = all(source.type == "cpu" for source in sources)
        pixels = torch.zeros(
            (len(images), 3, height, width),
            dtype=torch.uint8,
            device=torch.device("cpu") if is_on_host else device,
            pin_memory=is_on_host and device.type == "cuda",
        )
        for slot, image in zip(pixels, images, strict=True):
            _ = slot[:, : image.shape[1], : image.shape[2]].copy_(
                cls._move(image, pixels.device)
            )
        return cls(
            pixels=cls._move(pixels, device), sizes=sizes, channel_order=channel_order
        )

    @property
    def device(self) -> torch.device:
        """Device of the pixels."""
        return self.pixels.device

    @cached_property
    def device_sizes(self) -> torch.Tensor:
        """
        The sizes on the device of the pixels.

        Uploaded on first use, without making the host wait on CUDA, and kept.

        Returns
        -------
        torch.Tensor: (width, height) of each image, ``int64`` of shape (B, 2).
        """
        # torch.tensor copies; sharing the read-only array would warn, as tensors are always writable.
        return self._move(torch.tensor(self.sizes), self.device)

    @property
    def is_padded(self) -> bool:
        """Whether an image is smaller than ``pixels``, so that some pixels are padding."""
        height, width = self.pixels.shape[2:]
        return bool(np.any(self.sizes < np.array((width, height), dtype=np.int64)))

    def valid_mask(self) -> torch.Tensor:
        """
        Tell the pixels of the images from the padding.

        Returns
        -------
        torch.Tensor: True inside each image, ``bool`` of shape (B, Hmax, Wmax), on the
        device of the pixels.
        """
        height, width = self.pixels.shape[2:]
        columns = torch.arange(width, device=self.device)
        rows = torch.arange(height, device=self.device)
        is_column_inside = columns < self.device_sizes[:, :1]
        is_row_inside = rows < self.device_sizes[:, 1:]
        return is_row_inside[:, :, None] & is_column_inside[:, None, :]

    def to(self, device: torch.device) -> ImageBatch:
        """
        Move the batch to a device, without making the host wait on uploads to CUDA.

        Parameters
        ----------
        device: torch.device
            Destination.

        Returns
        -------
        ImageBatch: The batch on ``device``; this batch when it already is there.
        """
        pixels = self._move(self.pixels, device)
        if pixels is self.pixels:
            return self
        return ImageBatch(
            pixels=pixels, sizes=self.sizes, channel_order=self.channel_order
        )

    def select(
        self, indices: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.integer]]
    ) -> ImageBatch:
        """
        Copy the images at some positions into a batch padded to the largest of them.

        Parameters
        ----------
        indices: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.integer]]
            Integer positions on the host, in any order, repeats allowed; negative ones count
            from the end. A slice of the batch (``batch[2:5]``) copies nothing.

        Returns
        -------
        ImageBatch: The images, in the order of ``indices``.

        Raises
        ------
        IndexError
            If a position is out of range.
        """
        positions = np.arange(len(self))[np.asarray(indices, dtype=np.int64)]
        sizes: ImageSizes = self.sizes[positions]
        width, height = self._extent(sizes)
        rows = self._move(torch.as_tensor(positions), self.device)
        return ImageBatch(
            pixels=self.pixels[:, :, :height, :width].index_select(0, rows),
            sizes=sizes,
            channel_order=self.channel_order,
        )

    def __len__(self) -> int:
        """Return the number of images."""
        return int(self.pixels.shape[0])

    @overload
    def __getitem__(self, index: int) -> TensorImageContainer: ...

    @overload
    def __getitem__(self, index: slice) -> ImageBatch: ...

    def __getitem__(self, index: int | slice) -> TensorImageContainer | ImageBatch:
        """
        View one image without its padding, or a range of images as a batch; nothing is copied.

        A range is trimmed to the largest image in it. Its step must be positive.
        """
        if isinstance(index, slice):
            sizes: ImageSizes = self.sizes[index]
            width, height = self._extent(sizes)
            return ImageBatch(
                pixels=self.pixels[index, :, :height, :width],
                sizes=sizes,
                channel_order=self.channel_order,
            )
        width, height = self.sizes.item(index, 0), self.sizes.item(index, 1)
        return TensorImageContainer(
            value=self.pixels[index, :, :height, :width],
            channel_order=self.channel_order,
        )

    @override
    def __repr__(self) -> str:
        """Describe the batch without its pixels."""
        return (
            f"{self.__class__.__name__}(sizes={self.sizes.tolist()}, "
            + f"channel_order={self.channel_order}, device={self.device})"
        )

    @staticmethod
    def _extent(sizes: ImageSizes) -> tuple[int, int]:
        return int(sizes[:, 0].max(initial=0)), int(sizes[:, 1].max(initial=0))

    @staticmethod
    def _move(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        # PyTorch's pinned allocator keeps the staging memory until the copy has run. Other pairs of devices copy
        # synchronously: a non-blocking copy to the host would hand out pixels that have not arrived.
        if tensor.device.type == "cpu" and device.type == "cuda":
            return tensor.pin_memory().to(device, non_blocking=True)
        return tensor.to(device)
