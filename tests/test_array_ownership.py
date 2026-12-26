from __future__ import annotations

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


def _assert_owned(array: np.ndarray, *sources: np.ndarray) -> None:
    assert array.flags.writeable
    assert array.flags.c_contiguous
    for source in sources:
        assert not np.shares_memory(array, source)


class TestArrayContainerInput:
    def test_caller_array_stays_writable(self, bgr_array: np.ndarray) -> None:
        container = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        assert bgr_array.flags.writeable
        bgr_array[0, 0, 0] = 7
        assert container.value[0, 0, 0] == 7  # a view, not a copy
        with pytest.raises(ValueError):
            container.value[0, 0, 0] = 0

    def test_crops_and_registration_do_not_freeze_the_caller(
        self, bgr_array: np.ndarray
    ) -> None:
        container = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        assert not container.crop((slice(0, 4), slice(0, 4))).value.flags.writeable
        registered = ArrayImageContainer.register(bgr_array, ChannelOrder.BGR)
        assert isinstance(registered, ArrayImageContainer)
        assert not registered.value.flags.writeable
        assert bgr_array.flags.writeable


class TestToArrayOwnership:
    @pytest.mark.parametrize(
        "order",
        [
            ChannelOrder.RGB,
            ChannelOrder.BGR,
            ChannelOrder.GRAY,
            ChannelOrder.HSV,
            ChannelOrder.LAB,
        ],
    )
    def test_pil_to_array_is_owned(
        self, rgb_pil_image: Image.Image, order: ChannelOrder
    ) -> None:
        container = PILImageContainer(
            value=rgb_pil_image, channel_order=ChannelOrder.RGB
        )
        array = container.to_array(order)
        _assert_owned(array, np.asarray(rgb_pil_image))
        array[...] = 0  # never reaches the image
        assert np.asarray(rgb_pil_image).any()

    def test_pil_bgr_is_reversed_and_contiguous(
        self, rgb_pil_image: Image.Image
    ) -> None:
        container = PILImageContainer(
            value=rgb_pil_image, channel_order=ChannelOrder.RGB
        )
        np.testing.assert_array_equal(
            container.to_array(ChannelOrder.BGR), np.asarray(rgb_pil_image)[..., ::-1]
        )

    @pytest.mark.parametrize(
        "order", [ChannelOrder.BGR, ChannelOrder.RGB, ChannelOrder.GRAY]
    )
    def test_array_to_array_is_owned(
        self, bgr_array: np.ndarray, order: ChannelOrder
    ) -> None:
        container = ArrayImageContainer(value=bgr_array, channel_order=ChannelOrder.BGR)
        _assert_owned(container.to_array(order), bgr_array, container.value)

    def test_tensor_to_array_is_owned(self, bgr_tensor: torch.Tensor) -> None:
        container = TensorImageContainer(
            value=bgr_tensor, channel_order=ChannelOrder.BGR
        )
        array = container.to_array(ChannelOrder.BGR)
        _assert_owned(array, bgr_tensor.numpy())
