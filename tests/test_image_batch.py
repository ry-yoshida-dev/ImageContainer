from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    HighBitDepth,
    ImageBatch,
    ImageInput,
    PILImageContainer,
    TensorImageContainer,
)

# (width, height)
SIZES: list[tuple[int, int]] = [(7, 5), (4, 9), (3, 2)]


@pytest.fixture
def images() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randint(
            1, 256, (3, height, width), dtype=torch.uint8, generator=generator
        )
        for width, height in SIZES
    ]


class TestFromTensors:
    def test_pads_and_keeps_sizes(
        self, images: list[torch.Tensor], device: torch.device
    ) -> None:
        batch = ImageBatch.from_tensors(images, device=device)
        assert batch.device.type == device.type
        assert batch.pixels.shape == (3, 3, 9, 7)
        assert batch.sizes.tolist() == [list(size) for size in SIZES]
        assert batch.sizes.dtype == np.int64
        assert batch.device_sizes.device == batch.device
        assert np.array_equal(batch.device_sizes.cpu().numpy(), batch.sizes)
        assert batch.is_padded
        host = batch.pixels.cpu()
        for slot, image in zip(host, images, strict=True):
            height, width = image.shape[1:]
            assert torch.equal(slot[:, :height, :width], image)
            assert not slot[:, height:].any()
            assert not slot[:, :, width:].any()

    def test_device_images_stay_there(
        self, images: list[torch.Tensor], device: torch.device
    ) -> None:
        batch = ImageBatch.from_tensors([image.to(device) for image in images])
        assert batch.device.type == device.type
        assert torch.equal(batch.pixels.cpu(), ImageBatch.from_tensors(images).pixels)

    def test_mixed_devices_need_a_device(
        self, images: list[torch.Tensor], device: torch.device
    ) -> None:
        mixed = [images[0].to(device), *images[1:]]
        if device.type != "cpu":
            with pytest.raises(ValueError, match="several devices"):
                _ = ImageBatch.from_tensors(mixed)
        batch = ImageBatch.from_tensors(mixed, device=device)
        assert torch.equal(batch.pixels.cpu(), ImageBatch.from_tensors(images).pixels)

    def test_single_image_is_not_copied(self, images: list[torch.Tensor]) -> None:
        batch = ImageBatch.from_tensors(images[:1])
        assert batch.pixels.data_ptr() == images[0].data_ptr()
        assert not batch.is_padded

    def test_empty(self, device: torch.device) -> None:
        batch = ImageBatch.from_tensors([], device=device)
        assert len(batch) == 0
        assert batch.pixels.shape == (0, 3, 0, 0)
        assert batch.device_sizes.shape == (0, 2)
        assert batch.valid_mask().shape == (0, 0, 0)
        assert not batch.is_padded

    @pytest.mark.parametrize(
        "image",
        [
            torch.zeros((3, 4, 4)),
            torch.zeros((1, 4, 4), dtype=torch.uint8),
            torch.zeros((3, 0, 4), dtype=torch.uint8),
            torch.zeros((2, 3, 4, 4), dtype=torch.uint8),
        ],
    )
    def test_rejects_other_tensors(self, image: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="uint8 of shape"):
            _ = ImageBatch.from_tensors([image])


class TestFromTensor:
    def test_shares_memory(self, device: torch.device) -> None:
        pixels = torch.zeros((2, 3, 4, 6), dtype=torch.uint8, device=device)
        batch = ImageBatch.from_tensor(pixels, channel_order=ChannelOrder.BGR)
        assert batch.pixels is pixels
        assert batch.sizes.tolist() == [[6, 4], [6, 4]]
        assert batch.channel_order == ChannelOrder.BGR
        assert not batch.is_padded
        assert batch.valid_mask().all()

    def test_rejects_single_image(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            _ = ImageBatch.from_tensor(torch.zeros((3, 4, 6), dtype=torch.uint8))


class TestFromInputs:
    @pytest.mark.parametrize("channel_order", [ChannelOrder.RGB, ChannelOrder.BGR])
    def test_every_input_kind(
        self, device: torch.device, channel_order: ChannelOrder
    ) -> None:
        rgb = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        chw = torch.as_tensor(rgb.copy()).permute(2, 0, 1)
        pil = Image.fromarray(rgb)
        inputs: list[ImageInput] = [
            pil,
            PILImageContainer(pil, ChannelOrder.RGB),
            ArrayImageContainer(rgb[..., ::-1], ChannelOrder.BGR),
            ArrayImageContainer(rgb, ChannelOrder.RGB),
            TensorImageContainer(chw.to(device), ChannelOrder.RGB),
            TensorImageContainer(chw.flip(0), ChannelOrder.BGR),
        ]
        batch = ImageBatch.from_inputs(
            inputs, channel_order=channel_order, device=device
        )
        expected = chw if channel_order == ChannelOrder.RGB else chw.flip(0)
        assert batch.channel_order == channel_order
        assert batch.device.type == device.type
        for image in batch.pixels.cpu():
            assert torch.equal(image, expected)

    def test_one_image_and_none(self, device: torch.device) -> None:
        rgb = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        batch = ImageBatch.from_inputs([Image.fromarray(rgb)], device=device)
        assert np.array_equal(batch.pixels[0].permute(1, 2, 0).cpu().numpy(), rgb)
        assert len(ImageBatch.from_inputs([], device=device)) == 0

    def test_transparency_and_high_bit_depth(self) -> None:
        clear = Image.new("RGBA", (2, 2), (10, 20, 30, 0))
        assert (ImageBatch.from_inputs([clear]).pixels == 255).all()
        deep = Image.fromarray(np.full((2, 2), 4096, dtype=np.uint16))
        with pytest.raises(ValueError):
            _ = ImageBatch.from_inputs([deep], high_bit_depth=HighBitDepth.RAISE)

    def test_rejects_gray_order(self) -> None:
        with pytest.raises(ValueError, match="three channels"):
            _ = ImageBatch.from_inputs([], channel_order=ChannelOrder.GRAY)


class TestSubBatches:
    def test_slice_is_a_trimmed_view(
        self, images: list[torch.Tensor], device: torch.device
    ) -> None:
        batch = ImageBatch.from_tensors(images, device=device)
        part = batch[1:]
        assert part.pixels.shape == (2, 3, 9, 4)
        assert part.sizes.tolist() == [[4, 9], [3, 2]]
        assert np.array_equal(part.device_sizes.cpu().numpy(), part.sizes)
        assert (
            part.pixels.untyped_storage().data_ptr()
            == batch.pixels.untyped_storage().data_ptr()
        )
        assert torch.equal(part.pixels, batch.pixels[1:, :, :, :4])
        assert len(batch[3:]) == 0

    def test_index_gives_the_unpadded_image(
        self, images: list[torch.Tensor], device: torch.device
    ) -> None:
        batch = ImageBatch.from_tensors(images, device=device)
        assert torch.equal(batch[-1].value.cpu(), images[-1])
        assert [
            container.size for container in map(batch.__getitem__, range(3))
        ] == SIZES
        with pytest.raises(IndexError):
            _ = batch[3]

    def test_select(self, images: list[torch.Tensor], device: torch.device) -> None:
        batch = ImageBatch.from_tensors(images, device=device)
        picked = batch.select([-1, 0, 2])
        assert picked.sizes.tolist() == [[3, 2], [7, 5], [3, 2]]
        assert picked.pixels.shape == (3, 3, 5, 7)
        assert torch.equal(picked[1].value.cpu(), images[0])
        assert len(batch.select([])) == 0
        assert len(batch.select(np.array([1], dtype=np.int64))) == 1
        with pytest.raises(IndexError):
            _ = batch.select([3])


class TestImageBatch:
    def test_valid_mask(self, images: list[torch.Tensor], device: torch.device) -> None:
        batch = ImageBatch.from_tensors(images, device=device)
        mask = batch.valid_mask()
        assert mask.device == batch.device
        # The images hold no zeros, so the padding is exactly the zero pixels.
        assert torch.equal(mask, batch.pixels[:, 0] != 0)

    def test_to(self, images: list[torch.Tensor], device: torch.device) -> None:
        batch = ImageBatch.from_tensors(images)
        moved = batch.to(device)
        assert moved.device.type == device.type
        assert moved.to(device) is moved
        assert torch.equal(moved.to(torch.device("cpu")).pixels, batch.pixels)

    def test_sizes_are_an_owned_read_only_copy(self) -> None:
        sizes = np.array([[4, 3]], dtype=np.int64)
        batch = ImageBatch(
            torch.zeros((1, 3, 3, 4), dtype=torch.uint8), sizes, ChannelOrder.RGB
        )
        sizes[0, 0] = 1
        assert batch.sizes.tolist() == [[4, 3]]
        with pytest.raises(ValueError, match="read-only"):
            batch.sizes[0, 0] = 1

    @pytest.mark.parametrize(
        "sizes", [[[3, 4]], [[0, 3]], [[4, 3], [4, 3]], [[4, 3, 3]]]
    )
    def test_rejects_wrong_sizes(self, sizes: list[list[int]]) -> None:
        with pytest.raises(ValueError, match="sizes must be"):
            _ = ImageBatch(
                torch.zeros((1, 3, 3, 4), dtype=torch.uint8),
                np.array(sizes, dtype=np.int64),
                ChannelOrder.RGB,
            )

    def test_images_of_one_pixel_are_allowed(self) -> None:
        batch = ImageBatch(
            torch.zeros((2, 3, 3, 4), dtype=torch.uint8),
            np.array([[1, 3], [4, 1]], dtype=np.int64),
            ChannelOrder.RGB,
        )
        assert batch.sizes.tolist() == [[1, 3], [4, 1]]

    @pytest.mark.parametrize(
        "pixels",
        [
            torch.zeros((3, 3, 4), dtype=torch.uint8),
            torch.zeros((1, 1, 3, 4), dtype=torch.uint8),
            torch.zeros((1, 3, 3, 4)),
        ],
        ids=["no-batch", "one-channel", "float"],
    )
    def test_rejects_other_pixels(self, pixels: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="pixels must be uint8"):
            _ = ImageBatch(pixels, np.array([[4, 3]]), ChannelOrder.RGB)

    def test_rejects_gray(self) -> None:
        with pytest.raises(ValueError, match="three channels"):
            _ = ImageBatch.from_tensor(
                torch.zeros((1, 3, 3, 4), dtype=torch.uint8),
                channel_order=ChannelOrder.GRAY,
            )

    def test_repr_has_no_pixels(self, images: list[torch.Tensor]) -> None:
        text = repr(ImageBatch.from_tensors(images))
        assert "tensor" not in text
        assert "[7, 5]" in text
