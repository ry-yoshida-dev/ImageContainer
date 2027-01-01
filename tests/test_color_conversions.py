from __future__ import annotations

from itertools import product

import numpy as np
import pytest
import torch
from PIL import Image

from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    ImageBatch,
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
# The same colors as Pillow stores them: one turn of hue in 255 steps, and L*a*b* of the
# white point D50 rather than D65, with a* and b* as signed bytes. Green is L* 87.8, a* -79.3,
# b* 81.0 and blue L* 29.6, a* 68.3, b* -112.0.
PIL_PIXELS: dict[str, dict[ChannelOrder, tuple[int, ...]]] = {
    "green": {
        ChannelOrder.HSV: (85, 255, 255),
        ChannelOrder.LAB: (224, 256 - 79, 81),
    },
    "blue": {
        ChannelOrder.HSV: (170, 255, 255),
        ChannelOrder.LAB: (75, 68, 256 - 112),
    },
}
COLOR_ORDERS: list[ChannelOrder] = [
    order for order in ChannelOrder if order is not ChannelOrder.GRAY
]
# 8-bit Lab values lose a little of a saturated color.
TOLERANCE: int = 8
# Pillow's own way back from 8-bit Lab is up to 22 levels off for pure blue.
PILLOW_LAB_TOLERANCE: int = 24


def image_of(pixel: tuple[int, ...]) -> UInt8Image:
    """Image of 2 x 3 equal pixels; a single value gives a grayscale image."""
    image: UInt8Image = np.tile(np.array(pixel, dtype=np.uint8), (2, 3, 1))
    return image[..., 0] if len(pixel) == 1 else image


def assert_pixels(
    image: np.ndarray, pixel: tuple[int, ...], tolerance: int = TOLERANCE
) -> None:
    """Every pixel of the image has the color, up to rounding."""
    expected = image_of(pixel)
    assert image.shape == expected.shape
    assert image.dtype == np.uint8
    np.testing.assert_allclose(
        image.astype(np.int64), expected.astype(np.int64), atol=tolerance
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

    @pytest.mark.parametrize("color", PIXELS)
    def test_lab_becomes_an_image_with_the_values_of_pillow(self, color: str) -> None:
        image = image_of(PIXELS[color][ChannelOrder.LAB])
        for converted in (
            ArrayImageContainer(value=image, channel_order=ChannelOrder.LAB).to_PIL(),
            TensorImageContainer(
                value=tensor_of(image), channel_order=ChannelOrder.LAB
            ).to_PIL(),
        ):
            assert converted.mode == "LAB"
            assert_pixels(np.asarray(converted), PIL_PIXELS[color][ChannelOrder.LAB])
            container = PILImageContainer(
                value=converted, channel_order=ChannelOrder.LAB
            )
            assert_pixels(
                container.to_array(ChannelOrder.LAB), PIXELS[color][ChannelOrder.LAB]
            )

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


class TestBetweenContainers:
    """Pillow and OpenCV store HSV and LAB differently; arrays always hold OpenCV's values."""

    @pytest.mark.parametrize("color", PIXELS)
    @pytest.mark.parametrize("target", list(ChannelOrder))
    def test_rgb_images_give_arrays_as_opencv_stores_them(
        self, color: str, target: ChannelOrder
    ) -> None:
        pixel = PIXELS[color][ChannelOrder.RGB]
        container = PILImageContainer(
            value=Image.fromarray(image_of(pixel)), channel_order=ChannelOrder.RGB
        )
        expected = PIXELS[color][target]
        assert_pixels(container.to_array(target), expected)
        array = ArrayImageContainer.from_input(container, channel_order=target)
        if target is not ChannelOrder.GRAY:
            assert_pixels(array.to_array(ChannelOrder.RGB), pixel)

    @pytest.mark.parametrize("color", PIXELS)
    @pytest.mark.parametrize(
        ("source", "target"),
        list(product([ChannelOrder.HSV, ChannelOrder.LAB], ChannelOrder)),
    )
    def test_hsv_and_lab_images_convert_to_every_order(
        self, color: str, source: ChannelOrder, target: ChannelOrder
    ) -> None:
        pixels = image_of(PIL_PIXELS[color][source])
        container = PILImageContainer(
            value=Image.fromarray(pixels, mode=source.pil_mode), channel_order=source
        )
        tolerance = PILLOW_LAB_TOLERANCE if source is ChannelOrder.LAB else TOLERANCE
        assert_pixels(container.to_array(target), PIXELS[color][target], tolerance)

        image = container.to_ch_swapped_image(target)
        assert image.mode == target.pil_mode
        rgb = PIXELS[color][ChannelOrder.RGB]
        # BGR has no mode of its own, so that its image is an RGB one.
        expected = PIL_PIXELS[color].get(
            target, rgb if target is ChannelOrder.BGR else PIXELS[color][target]
        )
        assert_pixels(np.asarray(image), expected, tolerance)

    def test_lab_images_have_gray_planes_and_statistics(self) -> None:
        container = PILImageContainer(
            value=Image.new("RGB", (3, 2), (0, 255, 0)).convert("LAB"),
            channel_order=ChannelOrder.LAB,
        )
        assert container.to_gray().mode == "L"
        assert container.mean_gray == pytest.approx(150, abs=TOLERANCE)
        np.testing.assert_allclose(
            container.mean_bgr, [0, 255, 0], atol=PILLOW_LAB_TOLERANCE
        )
        assert container.compute_histogram()[142:159].sum() == 6
        assert np.all(container.to_binary(100).value)

    def test_every_hue_of_an_image_stays_within_half_a_step(self) -> None:
        pixels: UInt8Image = np.full((1, 256, 3), 255, dtype=np.uint8)
        pixels[0, :, 0] = np.arange(256)
        container = PILImageContainer(
            value=Image.fromarray(pixels, mode="HSV"), channel_order=ChannelOrder.HSV
        )
        hues = container.to_array(ChannelOrder.HSV)[0, :, 0].astype(np.float64)
        assert np.all(hues < 180)
        degrees = np.abs(2.0 * hues - np.arange(256) * 360.0 / 255.0)
        # Half a step of 2 degrees, and the rounding of the 8-bit RGB value in between.
        assert np.all(np.minimum(degrees, 360.0 - degrees) <= 1.25)

    @pytest.mark.parametrize("order", [ChannelOrder.HSV, ChannelOrder.LAB])
    def test_batches_take_images_and_arrays_alike(self, order: ChannelOrder) -> None:
        rgb = image_of(PIXELS["green"][ChannelOrder.RGB])
        batch = ImageBatch.from_inputs(
            [
                Image.fromarray(rgb),
                ArrayImageContainer(value=rgb, channel_order=ChannelOrder.RGB),
            ],
            channel_order=order,
        )
        expected = tensor_of(image_of(PIXELS["green"][order])).to(torch.int64)
        difference = batch.pixels.to(torch.int64) - expected
        assert int(difference.abs().max()) <= TOLERANCE
