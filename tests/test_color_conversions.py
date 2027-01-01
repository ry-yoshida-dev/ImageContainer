from __future__ import annotations

from itertools import product

import numpy as np
import pytest
import torch
from PIL import Image

from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    PILImageContainer,
    TensorImageContainer,
)
from image_container.types import UInt8Image

# The same colors in every channel order, as OpenCV stores them: hue in units of 2 degrees,
# L* scaled by 2.55, a* and b* shifted by 128.
PIXELS: dict[str, dict[ChannelOrder, tuple[int, ...]]] = {
    "green": {
        ChannelOrder.RGB: (0, 255, 0),
        ChannelOrder.BGR: (0, 255, 0),
        ChannelOrder.GRAY: (150,),
        ChannelOrder.HSV: (60, 255, 255),
        ChannelOrder.LAB: (224, 42, 211),
    },
    "blue": {
        ChannelOrder.RGB: (0, 0, 255),
        ChannelOrder.BGR: (255, 0, 0),
        ChannelOrder.GRAY: (29,),
        ChannelOrder.HSV: (120, 255, 255),
        ChannelOrder.LAB: (82, 207, 20),
    },
}
COLOR_ORDERS: list[ChannelOrder] = [
    order for order in ChannelOrder if order is not ChannelOrder.GRAY
]
# 8-bit Lab values lose a little of a saturated color.
TOLERANCE: int = 8


def image_of(pixel: tuple[int, ...]) -> UInt8Image:
    """Image of 2 x 3 equal pixels; a single value gives a grayscale image."""
    image: UInt8Image = np.tile(np.array(pixel, dtype=np.uint8), (2, 3, 1))
    return image[..., 0] if len(pixel) == 1 else image


def assert_pixels(image: np.ndarray, pixel: tuple[int, ...]) -> None:
    """Every pixel of the image has the color, up to rounding."""
    expected = image_of(pixel)
    assert image.shape == expected.shape
    assert image.dtype == np.uint8
    np.testing.assert_allclose(
        image.astype(np.int64), expected.astype(np.int64), atol=TOLERANCE
    )


def tensor_of(image: UInt8Image) -> torch.Tensor:
    """The image as a (C, H, W) tensor."""
    return torch.as_tensor(np.atleast_3d(image).transpose(2, 0, 1).copy())


class TestBetweenOrders:
    @pytest.mark.parametrize("color", PIXELS)
    @pytest.mark.parametrize(
        ("source", "target"), list(product(COLOR_ORDERS, ChannelOrder))
    )
    def test_colors_convert_to_every_order(
        self, color: str, source: ChannelOrder, target: ChannelOrder
    ) -> None:
        image = image_of(PIXELS[color][source])
        array = ArrayImageContainer(value=image, channel_order=source)
        tensor = TensorImageContainer(value=tensor_of(image), channel_order=source)
        expected = PIXELS[color][target]

        assert_pixels(array.to_array(target), expected)
        assert_pixels(array.to_ch_swapped_image(target), expected)
        assert_pixels(tensor.to_array(target), expected)
        swapped = tensor.to_ch_swapped_image(target)
        assert swapped.shape == (len(expected), 2, 3)
        assert np.array_equal(
            swapped.numpy(), tensor_of(tensor.to_array(target)).numpy()
        )

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            (ChannelOrder.RGB, (150, 150, 150)),
            (ChannelOrder.BGR, (150, 150, 150)),
            (ChannelOrder.GRAY, (150,)),
            (ChannelOrder.HSV, (0, 0, 150)),
            (ChannelOrder.LAB, (158, 128, 128)),
        ],
    )
    def test_gray_converts_to_every_order(
        self, target: ChannelOrder, expected: tuple[int, ...]
    ) -> None:
        image = image_of((150,))
        array = ArrayImageContainer(value=image, channel_order=ChannelOrder.GRAY)
        tensor = TensorImageContainer(
            value=tensor_of(image), channel_order=ChannelOrder.GRAY
        )
        assert_pixels(array.to_array(target), expected)
        assert_pixels(tensor.to_array(target), expected)

    def test_three_channels_are_kept_or_made_from_gray(self) -> None:
        gray = ArrayImageContainer(
            value=image_of((150,)), channel_order=ChannelOrder.GRAY
        )
        hsv = ArrayImageContainer(
            value=image_of((60, 255, 255)), channel_order=ChannelOrder.HSV
        )
        assert_pixels(gray.to_3ch(), (150, 150, 150))
        assert np.array_equal(hsv.to_3ch(), hsv.value)


class TestToPIL:
    @pytest.mark.parametrize("color", PIXELS)
    @pytest.mark.parametrize(
        "order", [ChannelOrder.RGB, ChannelOrder.BGR, ChannelOrder.HSV]
    )
    def test_colors_become_rgb_images(self, color: str, order: ChannelOrder) -> None:
        image = image_of(PIXELS[color][order])
        for converted in (
            ArrayImageContainer(value=image, channel_order=order).to_PIL(),
            TensorImageContainer(value=tensor_of(image), channel_order=order).to_PIL(),
        ):
            assert converted.mode == "RGB"
            assert_pixels(np.asarray(converted), PIXELS[color][ChannelOrder.RGB])

    def test_gray_becomes_a_grayscale_image(self) -> None:
        image = image_of((150,))
        for converted in (
            ArrayImageContainer(value=image, channel_order=ChannelOrder.GRAY).to_PIL(),
            TensorImageContainer(
                value=tensor_of(image), channel_order=ChannelOrder.GRAY
            ).to_PIL(),
        ):
            assert converted.mode == "L"
            assert_pixels(np.asarray(converted), (150,))


class TestPILImages:
    @pytest.fixture
    def container(self) -> PILImageContainer:
        return PILImageContainer(
            value=Image.new("RGB", (3, 2), (0, 255, 0)), channel_order=ChannelOrder.RGB
        )

    def test_same_order_gives_a_copy(self, container: PILImageContainer) -> None:
        copied = container.to_ch_swapped_image(ChannelOrder.RGB)
        copied.putpixel((0, 0), (1, 2, 3))
        assert container.value.getpixel((0, 0)) == (0, 255, 0)

    def test_gray_and_hsv_images_have_their_mode(
        self, container: PILImageContainer
    ) -> None:
        gray = container.to_ch_swapped_image(ChannelOrder.GRAY)
        hsv = container.to_ch_swapped_image(ChannelOrder.HSV)
        assert (gray.mode, hsv.mode) == ("L", "HSV")
        assert_pixels(np.asarray(gray), (150,))
        assert_pixels(np.asarray(hsv.convert("RGB")), (0, 255, 0))

    def test_bgr_has_no_mode_of_its_own(self, container: PILImageContainer) -> None:
        blue = PILImageContainer(
            value=Image.new("RGB", (3, 2), (0, 0, 255)), channel_order=ChannelOrder.RGB
        )
        assert blue.to_ch_swapped_image(ChannelOrder.BGR).getpixel((0, 0)) == (
            0,
            0,
            255,
        )
        assert_pixels(blue.to_array(ChannelOrder.BGR), (255, 0, 0))
        assert_pixels(container.to_array(ChannelOrder.BGR), (0, 255, 0))

    def test_gray_images_convert_to_color(self) -> None:
        gray = PILImageContainer(
            value=Image.new("L", (3, 2), 150), channel_order=ChannelOrder.GRAY
        )
        assert_pixels(np.asarray(gray.to_3ch()), (150, 150, 150))
        converted = gray.to_ch_swapped_image(ChannelOrder.RGB)
        assert converted.mode == "RGB"
        assert_pixels(np.asarray(converted), (150, 150, 150))

    def test_hsv_images_convert_to_color(self, container: PILImageContainer) -> None:
        hsv = PILImageContainer(
            value=container.to_hsv_image(), channel_order=ChannelOrder.HSV
        )
        assert hsv.ch == 3
        assert hsv.to_3ch().mode == "HSV"
        assert hsv.mean_gray == 150.0
        assert_pixels(hsv.to_array(ChannelOrder.RGB), (0, 255, 0))
