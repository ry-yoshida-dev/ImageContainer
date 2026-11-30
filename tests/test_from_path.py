from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from image_container import ArrayImageContainer, PILImageContainer, TensorImageContainer
from image_container.ch_order import ChannelOrder

ORIENTATION_TAG = 0x0112
ROTATED_90_CW = 6


@pytest.fixture
def rotated_jpeg(tmp_path: Path) -> Path:
    """A 40x20 JPEG, red on its left half, whose Exif tag asks to turn it 90 degrees clockwise."""
    pixels = np.zeros((20, 40, 3), dtype=np.uint8)
    pixels[:, :20] = (255, 0, 0)
    pixels[:, 20:] = (0, 0, 255)
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = ROTATED_90_CW
    path = tmp_path / "rotated.jpg"
    Image.fromarray(pixels).save(path, exif=exif, quality=95)
    return path


class TestExifOrientation:
    def test_every_container_reads_upright(self, rotated_jpeg: Path) -> None:
        assert PILImageContainer.from_path(str(rotated_jpeg)).size == (20, 40)
        assert ArrayImageContainer.from_path(str(rotated_jpeg)).size == (20, 40)
        assert TensorImageContainer.from_path(str(rotated_jpeg)).size == (20, 40)

    def test_every_container_reads_stored(self, rotated_jpeg: Path) -> None:
        path = str(rotated_jpeg)
        for container_type in (
            PILImageContainer,
            ArrayImageContainer,
            TensorImageContainer,
        ):
            container = container_type.from_path(path, apply_exif_orientation=False)
            assert container.size == (40, 20)

    def test_upright_pixels_are_turned(self, rotated_jpeg: Path) -> None:
        pixels = np.asarray(
            PILImageContainer.from_path(str(rotated_jpeg)).value, dtype=np.uint8
        )
        np.testing.assert_array_equal(
            pixels[2:3, 10:11] > 128, [[[True, False, False]]]
        )

    def test_array_is_bgr(self, rotated_jpeg: Path) -> None:
        container = ArrayImageContainer.from_path(str(rotated_jpeg))
        assert container.channel_order == ChannelOrder.BGR
        np.testing.assert_array_equal(
            container.value[2:3, 10:11] > 128, [[[False, False, True]]]
        )


class TestDecoding:
    def test_pil_is_loaded_rgb(self, tmp_path: Path) -> None:
        path = tmp_path / "gray.png"
        Image.new("L", (8, 4), 128).save(path)
        container = PILImageContainer.from_path(str(path))
        assert container.value.mode == "RGB"
        assert container.channel_order == ChannelOrder.RGB

    def test_heic_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "image.heic"
        Image.new("RGB", (16, 8), (0, 255, 0)).save(path)
        container = ArrayImageContainer.from_path(str(path))
        assert container.size == (16, 8)
        np.testing.assert_array_equal(
            container.value[4:5, 8:9] > 128, [[[False, True, False]]]
        )

    def test_16bit_gray_is_scaled_like_opencv(self, tmp_path: Path) -> None:
        path = tmp_path / "gray16.png"
        wide = (np.arange(64 * 64).reshape(64, 64) * 16).astype(np.uint16)
        assert cv2.imwrite(str(path), wide)
        container = ArrayImageContainer.from_path(str(path))
        np.testing.assert_array_equal(container.value, cv2.imread(str(path)))
