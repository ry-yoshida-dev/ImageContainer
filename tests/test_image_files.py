from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_container import (
    ArrayImageContainer,
    HighBitDepth,
    ImageExtension,
    ImageFormat,
    ImageIterator,
    PILImageContainer,
    SkippedImageFile,
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "nested").mkdir(parents=True)
    Image.new("RGB", (4, 2), (255, 0, 0)).save(root / "b.png")
    Image.new("RGB", (4, 2), (0, 255, 0)).save(root / "A.JPG")
    Image.new("RGB", (4, 2), (0, 0, 255)).save(root / "photo.heic")
    Image.new("RGB", (4, 2), (9, 9, 9)).save(root / "nested" / "c.webp")
    _ = (root / "notes.txt").write_text("not an image")
    return root


class TestFindPaths:
    def test_directories_are_searched_recursively_and_sorted(self, tree: Path) -> None:
        paths = ImageIterator.find_paths([tree])
        assert [Path(path).relative_to(tree).as_posix() for path in paths] == [
            "A.JPG",
            "b.png",
            "nested/c.webp",
            "photo.heic",
        ]

    def test_non_recursive_search_and_extension_filter(self, tree: Path) -> None:
        assert [
            Path(path).name
            for path in ImageIterator.find_paths([str(tree)], is_recursive=False)
        ] == [
            "A.JPG",
            "b.png",
            "photo.heic",
        ]
        filtered = ImageIterator.find_paths(
            [tree], extensions=[ImageExtension.WEBP, ImageExtension.HEIC]
        )
        assert [Path(path).name for path in filtered] == ["c.webp", "photo.heic"]

    def test_files_are_kept_as_given_in_argument_order(self, tree: Path) -> None:
        paths = ImageIterator.find_paths([tree / "notes.txt", tree / "nested"])
        assert [Path(path).name for path in paths] == ["notes.txt", "c.webp"]

    def test_missing_paths_and_empty_results_raise(
        self, tree: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="no image file or directory"):
            _ = ImageIterator.find_paths([tree / "missing.png"])
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="no images found"):
            _ = ImageIterator.find_paths([empty])

    def test_extension_suffix(self) -> None:
        assert ImageExtension.HEIF.suffix == ".heif"


class TestStreaming:
    def test_heic_and_every_format_are_read_upright_rgb(self, tree: Path) -> None:
        iterator = ImageIterator(
            image_format=ImageFormat.PIL, paths=ImageIterator.find_paths([tree])
        )
        containers = list(iterator)
        assert all(isinstance(container, PILImageContainer) for container in containers)
        heic = containers[-1].to_array()
        assert bool((heic[:1, :1, :1] > 200).all())  # BGR: blue first
        assert list(iterator.pending_paths) == iterator.paths

    def test_unreadable_files_are_skipped_recorded_and_reported(
        self, tree: Path
    ) -> None:
        wide = tree / "wide.png"
        Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(wide)
        broken = tree / "broken.png"
        _ = broken.write_bytes(b"not a png")
        warnings = io.StringIO()
        iterator = ImageIterator(
            image_format=ImageFormat.ARRAY,
            paths=[
                str(broken),
                str(tree / "b.png"),
                str(wide),
                str(tree / "missing.png"),
            ],
            high_bit_depth=HighBitDepth.RAISE,
            is_unreadable_skipped=True,
            warnings=warnings,
        )
        containers = list(iterator)
        assert len(containers) == 1 and isinstance(containers[0], ArrayImageContainer)
        assert [skipped.path for skipped in iterator.skipped] == [
            str(broken),
            str(wide),
            str(tree / "missing.png"),
        ]
        assert all(
            isinstance(skipped, SkippedImageFile) and skipped.reason
            for skipped in iterator.skipped
        )
        assert warnings.getvalue().count("skipping ") == 3
        assert list(iterator.pending_paths) == [str(tree / "b.png")]
        # Iterating again starts over.
        assert len(list(iterator)) == 1
        assert len(iterator.skipped) == 3

    @pytest.mark.parametrize(
        ("error", "reason"),
        [(SyntaxError("bad tag"), "bad tag"), (TypeError(), "TypeError")],
    )
    def test_any_error_of_a_decoder_is_skipped(
        self,
        tree: Path,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        reason: str,
    ) -> None:
        def fail(*_args: object, **_kwargs: object) -> Image.Image:
            raise error

        iterator = ImageIterator(
            image_format=ImageFormat.PIL,
            paths=[str(tree / "b.png")],
            is_unreadable_skipped=True,
        )
        monkeypatch.setattr(Image, "open", fail)
        assert list(iterator) == []
        assert [skipped.reason for skipped in iterator.skipped] == [reason]

    def test_unreadable_files_raise_by_default(self, tree: Path) -> None:
        broken = tree / "broken.png"
        _ = broken.write_bytes(b"not a png")
        with pytest.raises(OSError):
            _ = list(ImageIterator(image_format=ImageFormat.PIL, paths=[str(broken)]))

    def test_settings_reach_the_decoder(self, tree: Path) -> None:
        transparent = tree / "transparent.png"
        Image.new("RGBA", (2, 2), (255, 0, 0, 0)).save(transparent)
        iterator = ImageIterator(
            image_format=ImageFormat.PIL, paths=[str(transparent)], background=(0, 0, 0)
        )
        assert next(iter(iterator)).to_array().max() == 0

    def test_pending_paths_pair_results_in_order(self, tree: Path) -> None:
        iterator = ImageIterator(
            image_format=ImageFormat.PIL, paths=ImageIterator.find_paths([tree])
        )
        for _ in iterator:
            path = iterator.pending_paths.popleft()
            assert Path(path).exists()
        assert not iterator.pending_paths


def test_distinct_stems_are_accepted() -> None:
    ImageIterator.check_distinct_stems(["a/1.jpg", "a/2.jpg"])


def test_repeated_stems_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"\['1'\]"):
        ImageIterator.check_distinct_stems(["a/1.jpg", "b/1.png", "b/2.png"])


@pytest.mark.parametrize(
    "paths", [["A.jpg", "a.png"], ["caf\u00e9.jpg", "cafe\u0301.png"]]
)
def test_stems_of_one_file_on_macos_are_rejected(paths: list[str]) -> None:
    with pytest.raises(ValueError, match="overwrite each other"):
        ImageIterator.check_distinct_stems([*paths, "b.png"])
