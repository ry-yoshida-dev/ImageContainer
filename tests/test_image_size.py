import pytest
from PIL import Image

from image_container import ImageSize


def test_from_image_reads_width_and_height() -> None:
    assert ImageSize.from_image(Image.new("RGB", (4, 3))) == ImageSize(
        width=4, height=3
    )


@pytest.mark.parametrize(("width", "height"), [(0, 1), (1, 0), (-1, 1)])
def test_sides_must_be_positive(width: int, height: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _ = ImageSize(width=width, height=height)
