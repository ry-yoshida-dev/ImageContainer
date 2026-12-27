from __future__ import annotations

import pytest

from image_container.extension import ImageExtension


class TestImageExtension:
    @pytest.mark.parametrize(
        ("ext", "is_lossless"),
        [
            (ImageExtension.PNG, True),
            (ImageExtension.TIFF, True),
            (ImageExtension.TIF, True),
            (ImageExtension.BMP, True),
            (ImageExtension.GIF, True),
            (ImageExtension.JPG, False),
            (ImageExtension.JPEG, False),
            (ImageExtension.HEIC, False),
            (ImageExtension.WEBP, False),
            (ImageExtension.AVIF, False),
        ],
    )
    def test_is_lossless(self, ext: ImageExtension, is_lossless: bool) -> None:
        assert ext.is_lossless is is_lossless

    @pytest.mark.parametrize(
        ("ext", "is_transparency_supported"),
        [
            (ImageExtension.PNG, True),
            (ImageExtension.GIF, True),
            (ImageExtension.HEIC, True),
            (ImageExtension.WEBP, True),
            (ImageExtension.AVIF, True),
            (ImageExtension.JPG, False),
            (ImageExtension.JPEG, False),
            (ImageExtension.TIFF, False),
            (ImageExtension.TIF, False),
            (ImageExtension.BMP, False),
        ],
    )
    def test_is_transparency_supported(
        self,
        ext: ImageExtension,
        is_transparency_supported: bool,
    ) -> None:
        assert ext.is_transparency_supported is is_transparency_supported
