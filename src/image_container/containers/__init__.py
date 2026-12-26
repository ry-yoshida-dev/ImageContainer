# The cycles through this module run only through TYPE_CHECKING imports of ImageInput.
# pyright: reportImportCycles=false
from PIL import Image

from .array import ArrayImageContainer
from .pil import PILImageContainer
from .tensor import TensorImageContainer

type ImageContainerType = ArrayImageContainer | PILImageContainer | TensorImageContainer

type ImageInput = Image.Image | ImageContainerType
"""
An image as callers hand it over: a PIL image of any mode, or a container of any channel order.

``PILImageContainer.from_input`` and ``ArrayImageContainer.from_input`` turn it into one channel order.
"""

__all__ = [
    "ArrayImageContainer",
    "ImageContainerType",
    "ImageInput",
    "PILImageContainer",
    "TensorImageContainer",
]
