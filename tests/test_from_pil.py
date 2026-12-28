from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    HighBitDepth,
    ImageInput,
    PILImageContainer,
    TensorImageContainer,
    UInt8Image,
)


def _rgb(container: PILImageContainer) -> UInt8Image:
    assert container.channel_order == ChannelOrder.RGB
    assert container.value.mode == "RGB"
    return np.asarray(container.value, dtype=np.uint8)


class TestTransparency:
    def test_alpha_is_composited_over_white(self) -> None:
        pixels = np.zeros((2, 2, 4), dtype=np.uint8)
        pixels[0, 0] = (
            255,
            0,
            0,
            0,
        )  # red that must not leak through full transparency
        pixels[0, 1] = (255, 0, 0, 255)
        pixels[1, 0] = (0, 0, 255, 128)
        rgb = _rgb(PILImageContainer.from_pil(Image.fromarray(pixels, mode="RGBA")))
        np.testing.assert_array_equal(rgb[:1, :1], [[(255, 255, 255)]])
        np.testing.assert_array_equal(rgb[:1, 1:], [[(255, 0, 0)]])
        np.testing.assert_allclose(rgb[1:, :1], [[(127, 127, 255)]], atol=1)

    def test_background_is_configurable(self) -> None:
        image = Image.new("LA", (2, 2), (200, 0))
        rgb = _rgb(PILImageContainer.from_pil(image, background=(10, 20, 30)))
        np.testing.assert_array_equal(rgb, np.full((2, 2, 3), (10, 20, 30)))

    @pytest.mark.parametrize("mode", ["La", "RGBa"])
    def test_premultiplied_alpha_is_composited(self, mode: str) -> None:
        straight = Image.new("LA", (2, 2), (200, 128))
        if mode == "RGBa":
            straight = straight.convert("RGBA")
        rgb = _rgb(PILImageContainer.from_pil(straight.convert(mode)))
        np.testing.assert_allclose(rgb, np.full((2, 2, 3), 227), atol=1)

    def test_transparent_palette_entry_is_composited(self) -> None:
        image = Image.new("P", (2, 1), 0)
        image.putpalette([255, 0, 0, 0, 255, 0])
        image.putpixel((1, 0), 1)
        image.info["transparency"] = 0
        rgb = _rgb(PILImageContainer.from_pil(image, background=(0, 0, 0)))
        np.testing.assert_array_equal(rgb, [[[0, 0, 0], [0, 255, 0]]])

    def test_alpha_of_the_palette_itself_is_composited(self) -> None:
        image = Image.new("RGBA", (2, 1), (255, 0, 0, 0)).quantize()
        assert "transparency" not in image.info
        rgb = _rgb(PILImageContainer.from_pil(image))
        np.testing.assert_array_equal(rgb, np.full((1, 2, 3), 255))

    def test_invalid_background_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="background"):
            _ = PILImageContainer.from_pil(
                Image.new("RGB", (1, 1)), background=(0, 0, 256)
            )

    def test_rgb_without_transparency_is_held_as_is(
        self, rgb_pil_image: Image.Image
    ) -> None:
        assert PILImageContainer.from_pil(rgb_pil_image).value is rgb_pil_image

    def test_other_modes_are_converted(self, gray_pil_image: Image.Image) -> None:
        rgb = _rgb(PILImageContainer.from_pil(gray_pil_image))
        np.testing.assert_array_equal(rgb[..., 0], np.asarray(gray_pil_image))


class TestHighBitDepth:
    @pytest.fixture
    def wide(self) -> Image.Image:
        return Image.fromarray(np.array([[0, 256, 4096, 65535]], dtype=np.uint16))

    def test_shift_keeps_the_top_8_bits(self, wide: Image.Image) -> None:
        rgb = _rgb(PILImageContainer.from_pil(wide, high_bit_depth=HighBitDepth.SHIFT))
        assert rgb[0, :, 0].tolist() == [0, 1, 16, 255]

    def test_stretch_fills_8_bits(self, wide: Image.Image) -> None:
        rgb = _rgb(
            PILImageContainer.from_pil(wide, high_bit_depth=HighBitDepth.STRETCH)
        )
        assert rgb[0, :, 0].tolist() == [0, 1, 16, 255]
        narrow = Image.fromarray(np.array([[1000, 1500, 2000]], dtype=np.uint16))
        stretched = _rgb(
            PILImageContainer.from_pil(narrow, high_bit_depth=HighBitDepth.STRETCH)
        )
        assert stretched[0, :, 0].tolist() == [0, 128, 255]

    def test_raise_rejects(self, wide: Image.Image) -> None:
        with pytest.raises(ValueError, match="high-bit-depth"):
            _ = PILImageContainer.from_pil(wide, high_bit_depth=HighBitDepth.RAISE)

    def test_float_images(self) -> None:
        values = np.array([[np.nan, -1.0, 100.4, 300.0, np.inf]], dtype=np.float32)
        image = Image.fromarray(values, mode="F")
        shifted = _rgb(
            PILImageContainer.from_pil(image, high_bit_depth=HighBitDepth.SHIFT)
        )
        assert shifted[0, :, 0].tolist() == [0, 0, 100, 255, 255]
        stretched = _rgb(
            PILImageContainer.from_pil(image, high_bit_depth=HighBitDepth.STRETCH)
        )
        assert stretched[0, :, 0].tolist() == [0, 0, 86, 255, 255]

    def test_constant_and_empty_ranges_become_black(self) -> None:
        constant = Image.fromarray(np.full((2, 2), 5.0, dtype=np.float32), mode="F")
        assert HighBitDepth.STRETCH.to_8_bit(constant).getextrema() == (0, 0)
        missing = Image.fromarray(np.full((2, 2), np.nan, dtype=np.float32), mode="F")
        assert HighBitDepth.STRETCH.to_8_bit(missing).getextrema() == (0, 0)

    def test_8_bit_images_are_untouched(self, gray_pil_image: Image.Image) -> None:
        assert HighBitDepth.RAISE.to_8_bit(gray_pil_image) is gray_pil_image
        assert not HighBitDepth.is_high_bit_depth(gray_pil_image)

    def test_from_path_takes_the_policy(self, tmp_path: Path) -> None:
        path = tmp_path / "gray16.png"
        Image.fromarray(np.array([[1000, 2000]], dtype=np.uint16)).save(path)
        stretched = ArrayImageContainer.from_path(
            str(path), high_bit_depth=HighBitDepth.STRETCH
        )
        assert stretched.value[0, :, 0].tolist() == [0, 255]
        with pytest.raises(ValueError, match="high-bit-depth"):
            _ = PILImageContainer.from_path(
                str(path), high_bit_depth=HighBitDepth.RAISE
            )

    @pytest.mark.parametrize("policy", [HighBitDepth.SHIFT, HighBitDepth.STRETCH])
    @pytest.mark.parametrize(
        ("transparent_level", "expected"),
        [(0, [255, 64, 64, 255]), (16384, [0, 255, 64, 255])],
    )
    def test_only_the_transparent_level_is_composited(
        self,
        tmp_path: Path,
        policy: HighBitDepth,
        transparent_level: int,
        expected: list[int],
    ) -> None:
        path = tmp_path / "transparent_gray16.png"
        # 16384 and 16385 share their top 8 bits.
        levels = np.array([[0, 16384, 16385, 65535]], dtype=np.uint16)
        Image.fromarray(levels).save(path, transparency=transparent_level)
        rgb = _rgb(PILImageContainer.from_path(str(path), high_bit_depth=policy))
        assert rgb[0, :, 0].tolist() == expected

    @pytest.mark.parametrize("mode", ["I;16", "I", "F"])
    def test_transparent_level_becomes_an_alpha_channel(self, mode: str) -> None:
        image = Image.fromarray(np.array([[0, 65535]], dtype=np.uint16)).convert(mode)
        assert HighBitDepth.SHIFT.to_8_bit(image).mode == "L"
        image.info["transparency"] = 0
        eight_bit = HighBitDepth.SHIFT.to_8_bit(image)
        assert eight_bit.mode == "LA"
        assert eight_bit.info == {}
        assert np.asarray(eight_bit).tolist() == [[[0, 0], [255, 255]]]

    def test_from_path_composites_alpha(self, tmp_path: Path) -> None:
        path = tmp_path / "transparent.png"
        Image.new("RGBA", (2, 2), (255, 0, 0, 0)).save(path)
        np.testing.assert_array_equal(
            TensorImageContainer.from_path(str(path)).to_array(ChannelOrder.RGB),
            np.full((2, 2, 3), 255),
        )
        np.testing.assert_array_equal(
            PILImageContainer.from_path(str(path), background=(0, 0, 0)).to_array(
                ChannelOrder.RGB
            ),
            0,
        )


class TestFromInput:
    def test_pil_images_go_through_from_pil(self) -> None:
        container = PILImageContainer.from_input(
            Image.new("RGBA", (1, 1), (9, 9, 9, 0))
        )
        np.testing.assert_array_equal(_rgb(container), [[[255, 255, 255]]])

    def test_rgb_pil_containers_are_returned_as_is(
        self, rgb_pil_image: Image.Image
    ) -> None:
        container = PILImageContainer(
            value=rgb_pil_image, channel_order=ChannelOrder.RGB
        )
        assert PILImageContainer.from_input(container) is container

    @pytest.mark.parametrize("channel_order", [ChannelOrder.BGR, ChannelOrder.GRAY])
    def test_containers_are_converted_by_channel_order(
        self, bgr_array: np.ndarray, channel_order: ChannelOrder
    ) -> None:
        source = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        image = ArrayImageContainer(
            value=source.to_array(channel_order), channel_order=channel_order
        )
        image_input: ImageInput = image
        np.testing.assert_array_equal(
            _rgb(PILImageContainer.from_input(image_input)),
            image.to_array(ChannelOrder.RGB),
        )

    def test_array_from_input(
        self, bgr_array: np.ndarray, bgr_tensor: torch.Tensor
    ) -> None:
        bgr = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        assert ArrayImageContainer.from_input(bgr) is bgr
        rgb = ArrayImageContainer.from_input(bgr, channel_order=ChannelOrder.RGB)
        np.testing.assert_array_equal(rgb.value, bgr_array[..., ::-1])
        tensor = TensorImageContainer(value=bgr_tensor, channel_order=ChannelOrder.BGR)
        np.testing.assert_array_equal(
            ArrayImageContainer.from_input(
                tensor, channel_order=ChannelOrder.RGB
            ).value,
            bgr_array[..., ::-1],
        )
        transparent = ArrayImageContainer.from_input(
            Image.new("RGBA", (1, 1), (9, 9, 9, 0)),
            channel_order=ChannelOrder.RGB,
            background=(1, 2, 3),
        )
        assert transparent.value.tolist() == [[[1, 2, 3]]]
        with pytest.raises(ValueError, match="high-bit-depth"):
            _ = ArrayImageContainer.from_input(
                Image.fromarray(np.zeros((1, 1), dtype=np.uint16)),
                high_bit_depth=HighBitDepth.RAISE,
            )
