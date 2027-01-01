from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from image_container import ArrayImageContainer, ChannelOrder, PILImageContainer
from image_container.types import ImageArray, UInt8Image

type Container = ArrayImageContainer | PILImageContainer


def gray_container(image: UInt8Image) -> ArrayImageContainer:
    """Container of a grayscale array."""
    return ArrayImageContainer(value=image, channel_order=ChannelOrder.GRAY)


@pytest.fixture(params=["array", "pil"])
def quarters(request: pytest.FixtureRequest) -> Container:
    """Four RGB pixels: two black ones above, a red and a gray one below."""
    image: UInt8Image = np.array(
        [[[0, 0, 0], [0, 0, 0]], [[200, 0, 0], [40, 40, 40]]], dtype=np.uint8
    )
    if request.param == "array":  # pyright: ignore[reportAny]
        return ArrayImageContainer(value=image, channel_order=ChannelOrder.RGB)
    return PILImageContainer(
        value=Image.fromarray(image), channel_order=ChannelOrder.RGB
    )


class TestStatistics:
    def test_channels_are_in_bgr_order(self, quarters: Container) -> None:
        np.testing.assert_allclose(quarters.mean_bgr, [10.0, 10.0, 60.0])
        np.testing.assert_array_equal(quarters.max_bgr, [40, 40, 200])
        np.testing.assert_array_equal(quarters.min_bgr, [0, 0, 0])

    def test_gray_uses_the_luma_of_the_colors(self, quarters: Container) -> None:
        # Red of 200 has a luma of 0.299 * 200 = 59.8.
        assert quarters.max_gray == 60.0
        assert quarters.min_gray == 0.0
        assert quarters.mean_gray == pytest.approx((60 + 40) / 4)


class TestHistogram:
    def test_counts_every_level(self, quarters: Container) -> None:
        gray = np.zeros((256, 1))
        gray[[0, 40, 60], 0] = [2, 1, 1]
        bgr = np.zeros((256, 3))
        bgr[[0, 40, 200]] = [[3, 3, 2], [1, 1, 1], [0, 0, 1]]
        np.testing.assert_array_equal(quarters.compute_histogram(), gray)
        np.testing.assert_array_equal(
            quarters.compute_histogram(histogram_order=ChannelOrder.BGR), bgr
        )

    def test_bins_divide_the_range(self, quarters: Container) -> None:
        gray: ImageArray = quarters.compute_histogram(bins=2, hist_range=(0.0, 100.0))
        bgr: ImageArray = quarters.compute_histogram(
            bins=2, hist_range=(0.0, 100.0), histogram_order=ChannelOrder.BGR
        )
        np.testing.assert_array_equal(gray, [[3], [1]])
        # The red channel of 200 lies beyond the range.
        np.testing.assert_array_equal(bgr, [[4, 4, 3], [0, 0, 0]])

    @pytest.mark.parametrize("bins", [256, 128])
    def test_mask_limits_the_pixels(self, quarters: Container, bins: int) -> None:
        mask: UInt8Image = np.array([[1, 0], [0, 255]], dtype=np.uint8)
        # One black and one gray pixel stay.
        expected = np.zeros((bins, 3))
        expected[[0, 40 * bins // 256]] = 1
        np.testing.assert_array_equal(
            quarters.compute_histogram(bins=bins, mask=mask), expected[:, :1]
        )
        np.testing.assert_array_equal(
            quarters.compute_histogram(
                bins=bins, mask=mask, histogram_order=ChannelOrder.BGR
            ),
            expected,
        )

    @pytest.mark.parametrize("bins", [256, 128])
    def test_other_orders_are_rejected(self, quarters: Container, bins: int) -> None:
        with pytest.raises(ValueError, match="histogram_order must be"):
            _ = quarters.compute_histogram(bins=bins, histogram_order=ChannelOrder.HSV)


class TestGradients:
    def test_sobel_of_a_ramp(self) -> None:
        # The kernel weighs 1, 2, 1 rows of differences over two pixels: 4 * 2 * slope.
        ramp: UInt8Image = np.tile(np.arange(0, 60, 3, dtype=np.uint8)[::-1], (8, 1))
        signed: ImageArray = gray_container(ramp).sobel(is_uint8_output=False)
        absolute: ImageArray = gray_container(ramp).sobel()
        transposed: ImageArray = gray_container(ramp.T).sobel(is_uint8_output=False)
        assert signed.dtype == np.float64
        assert absolute.dtype == np.uint8
        assert np.all(np.equal(signed[1:-1, 1:-1], [-24.0, 0.0]))
        assert np.all(np.equal(absolute[1:-1, 1:-1], [24, 0]))
        assert np.all(np.equal(transposed[1:-1, 1:-1], [0.0, -24.0]))

    def test_laplacian_of_a_parabola(self) -> None:
        # The second derivative of -x^2 is -2; the 3 x 3 kernel multiplies it by 4.
        x: ImageArray = np.arange(-7, 8)
        parabola: UInt8Image = np.tile(200 - x**2, (8, 1)).astype(np.uint8)
        container = gray_container(parabola)
        signed: ImageArray = container.laplacian(is_uint8_output=False)
        plain: ImageArray = container.laplacian(ksize=1, is_uint8_output=False)
        assert signed.dtype == np.float64
        assert np.all(np.equal(signed[1:-1, 1:-1], -8.0))
        assert np.all(np.equal(plain[1:-1, 1:-1], -2.0))
        assert np.all(np.equal(container.laplacian()[1:-1, 1:-1], 8))


class TestEqualization:
    @pytest.fixture
    def faint(self) -> UInt8Image:
        """Two neighboring levels, one per half."""
        image: UInt8Image = np.full((32, 32), 100, dtype=np.uint8)
        image[:, 16:] = 110
        return image

    def test_histogram_equalization_spreads_two_levels(self, faint: UInt8Image) -> None:
        equalized = gray_container(faint).equalize_histogram()
        assert np.array_equal(equalized, np.where(np.equal(faint, 100), 0, 255))

    def test_color_images_are_equalized_in_lightness(self, faint: UInt8Image) -> None:
        for order in (ChannelOrder.BGR, ChannelOrder.RGB):
            gray = ArrayImageContainer(
                value=np.dstack([faint] * 3), channel_order=order
            )
            equalized: UInt8Image = gray.equalize_histogram()
            expected: ImageArray = np.where(np.equal(faint, 100), 0, 255)[..., None]
            np.testing.assert_allclose(
                equalized.astype(np.int64), np.repeat(expected, 3, axis=2), atol=2
            )

    def test_color_order_is_kept(self) -> None:
        # Hue survives a change of lightness, so the image stays blue overall.
        rgb: UInt8Image = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[..., 2] = np.arange(100, 132, dtype=np.uint8)
        container = ArrayImageContainer(value=rgb, channel_order=ChannelOrder.RGB)
        swapped = ArrayImageContainer(
            value=rgb[..., ::-1], channel_order=ChannelOrder.BGR
        )
        for result, other in (
            (container.clahe(), swapped.clahe()),
            (container.equalize_histogram(), swapped.equalize_histogram()),
        ):
            assert np.array_equal(result, other[..., ::-1])
            assert np.sum(result[..., 2]) > np.sum(result[..., 0])

    def test_clahe_raises_local_contrast_up_to_its_limit(self) -> None:
        ramp: UInt8Image = np.tile(np.arange(100, 132, dtype=np.uint8), (32, 1))
        container = gray_container(ramp)
        weak: UInt8Image = container.clahe(clip_limit=1.0, tile_grid_size=(1, 1))
        strong: UInt8Image = container.clahe(clip_limit=40.0, tile_grid_size=(1, 1))
        assert np.ptp(weak) < np.ptp(strong)
        assert np.ptp(strong) > np.ptp(ramp)


class TestHashes:
    HASHES: list[tuple[str, tuple[int, int]]] = [
        ("phash", (1, 8)),
        ("average_hash", (1, 8)),
        ("block_mean_hash", (1, 32)),
        ("color_moment_hash", (1, 42)),
        ("marr_hildreth_hash", (1, 72)),
        ("radial_variance_hash", (1, 40)),
    ]

    @staticmethod
    def hash_of(container: ArrayImageContainer, name: str) -> ImageArray:
        """The hash that the property of that name gives."""
        hashes: dict[str, ImageArray] = {
            "phash": container.phash,
            "average_hash": container.average_hash,
            "block_mean_hash": container.block_mean_hash,
            "color_moment_hash": container.color_moment_hash,
            "marr_hildreth_hash": container.marr_hildreth_hash,
            "radial_variance_hash": container.radial_variance_hash,
        }
        return hashes[name]

    @pytest.mark.parametrize(("name", "shape"), HASHES)
    def test_hash_describes_the_picture_not_the_channel_order(
        self, name: str, shape: tuple[int, int], bgr_array: UInt8Image
    ) -> None:
        bgr = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        rgb = ArrayImageContainer(
            value=bgr_array[..., ::-1], channel_order=ChannelOrder.RGB
        )
        other = ArrayImageContainer(
            value=bgr_array[:, ::-1] // 2, channel_order=ChannelOrder.BGR
        )
        value = self.hash_of(bgr, name)
        assert value.shape == shape
        assert np.array_equal(value, self.hash_of(rgb, name))
        assert not np.array_equal(value, self.hash_of(other, name))

    def test_average_hash_marks_the_bright_half(self) -> None:
        image: UInt8Image = np.zeros((32, 32), dtype=np.uint8)
        image[:, 16:] = 255
        bits = np.unpackbits(gray_container(image).average_hash.astype(np.uint8))
        flipped = np.unpackbits(
            gray_container(image[:, ::-1]).average_hash.astype(np.uint8)
        )
        assert np.count_nonzero(bits) == 32
        assert np.array_equal(bits, 1 - flipped)
