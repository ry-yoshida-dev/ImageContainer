from __future__ import annotations

import os
import unicodedata
from collections import Counter, deque
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from .containers.array import ArrayImageContainer
from .containers.pil import PILImageContainer
from .extension import ImageExtension
from .format import ImageFormat
from .high_bit_depth import HighBitDepth
from .utils.skipped_image_file import SkippedImageFile

SupportedContainer = ArrayImageContainer | PILImageContainer

ALL_EXTENSIONS: tuple[ImageExtension, ...] = tuple(ImageExtension)
"""Every supported extension, the default filter of `ImageIterator.find_paths`."""


@dataclass(frozen=True)
class ImageIterator:
    """
    Read image files one at a time while they are consumed and yield containers.

    Files are decoded by `from_path`: every format Pillow opens, HEIF/HEIC included,
    turned upright by their Exif orientation, transparency composited over
    ``background`` and high bit depths handled by ``high_bit_depth``. Collect the
    paths with :meth:`find_paths` or :meth:`from_dir`.

    With ``is_unreadable_skipped``, a file that cannot be decoded or converted is
    recorded in ``skipped`` and reported on ``warnings`` instead of stopping a run
    over a whole directory. The path of every yielded image is queued in
    ``pending_paths``; a consumer producing one result per image in input order, such
    as a batched model, pops the path of each result from its front.

    Attributes
    ----------
    image_format : ImageFormat
        Output container format.
    paths : list[str]
        Image file paths, read in order.
    is_exif_orientation_applied : bool
        Whether pixels are turned upright by the Exif ``Orientation`` tag.
    background : tuple[int, int, int]
        RGB color transparent pixels are composited over.
    high_bit_depth : HighBitDepth
        How 16-bit and float images are brought down to 8 bits; ``RAISE`` with
        ``is_unreadable_skipped`` skips them.
    is_unreadable_skipped : bool
        Whether files that cannot be used are skipped and recorded instead of raising.
    warnings : TextIO | None
        Stream each skipped file is reported on as ``skipping <path>: <reason>``, or
        None to only record it.
    pending_paths : deque[str]
        Paths of the images yielded and not yet popped by the consumer, oldest first;
        reset when an iteration starts.
    skipped : list[SkippedImageFile]
        Files skipped so far, in order; reset when an iteration starts.

    Raises
    ------
    ValueError
        If ``paths`` is empty.
    """

    image_format: ImageFormat
    paths: list[str] = field(default_factory=list[str])
    is_exif_orientation_applied: bool = True
    background: tuple[int, int, int] = (255, 255, 255)
    high_bit_depth: HighBitDepth = HighBitDepth.SHIFT
    is_unreadable_skipped: bool = False
    warnings: TextIO | None = None
    pending_paths: deque[str] = field(default_factory=deque[str], init=False)
    skipped: list[SkippedImageFile] = field(
        default_factory=list[SkippedImageFile], init=False
    )

    def __post_init__(self) -> None:
        """
        Validate initialization parameters.
        """
        if len(self.paths) == 0:
            raise ValueError("paths must contain at least one file path.")

    @staticmethod
    def find_paths(
        paths: Sequence[str | os.PathLike[str]],
        *,
        is_recursive: bool = True,
        extensions: Collection[ImageExtension] = ALL_EXTENSIONS,
    ) -> list[str]:
        """
        Expand files and directories into image file paths.

        Parameters
        ----------
        paths : Sequence[str | os.PathLike[str]]
            Image files, kept as given whatever their suffix, and directories, searched
            for files whose suffix (any case) is one of ``extensions``.
        is_recursive : bool
            Whether directories are searched with their sub-directories.
        extensions : Collection[ImageExtension]
            Extensions of the files taken from directories.

        Returns
        -------
        list[str]
            Image files in the order of ``paths``, each directory's sorted by path.

        Raises
        ------
        FileNotFoundError
            If a path does not exist or no image file is found.
        """
        suffixes = frozenset(extension.suffix for extension in extensions)
        image_paths: list[str] = []
        for path in map(Path, paths):
            if path.is_dir():
                image_paths.extend(
                    ImageIterator._directory_images(path, is_recursive, suffixes)
                )
            elif path.is_file():
                image_paths.append(str(path))
            else:
                raise FileNotFoundError(f"no image file or directory at {path}")
        if not image_paths:
            raise FileNotFoundError(
                f"no images found in {[os.fspath(path) for path in paths]}"
            )
        return image_paths

    @staticmethod
    def check_distinct_stems(paths: Sequence[str | os.PathLike[str]]) -> None:
        """
        Check that outputs named after the stem of each image would not overwrite each other.

        Stems differing only in case or Unicode normalization count as one on every system, since the default file
        systems of macOS and Windows take, for example, ``A.json`` and ``a.json`` for the same file.

        Parameters
        ----------
        paths : Sequence[str | os.PathLike[str]]
            Image files, such as those of :meth:`find_paths`, whose directories may differ.

        Raises
        ------
        ValueError
            If several files share a stem, such as ``a/1.jpg`` and ``b/1.png``, or ``A.jpg`` and ``a.png``.
        """
        stems = [Path(path).stem for path in paths]
        keys = [unicodedata.normalize("NFC", stem).casefold() for stem in stems]
        key_counts = Counter(keys)
        repeated_stems = sorted(
            {stem for stem, key in zip(stems, keys, strict=True) if key_counts[key] > 1}
        )
        if repeated_stems:
            raise ValueError(
                f"images would overwrite each other's output, sharing the names {repeated_stems}."
            )

    @classmethod
    def from_dir(
        cls,
        dir_path: str,
        image_format: ImageFormat,
    ) -> ImageIterator:
        """
        Build an iterator over the image files under a directory and its sub-directories.

        Parameters
        ----------
        dir_path : str
            Target directory path.
        image_format : ImageFormat
            Output container format.

        Returns
        -------
        ImageIterator
            Configured iterator with collected file paths, sorted.

        Raises
        ------
        ValueError
            If the directory does not exist or holds no image file.
        """
        target_dir = Path(dir_path)
        if not target_dir.is_dir():
            raise ValueError(f"Directory does not exist: {dir_path}")
        suffixes = frozenset(extension.suffix for extension in ALL_EXTENSIONS)
        paths = cls._directory_images(target_dir, True, suffixes)
        if len(paths) == 0:
            raise ValueError(f"No image files found in directory: {dir_path}")
        return cls(image_format=image_format, paths=paths)

    def __iter__(self) -> Iterator[SupportedContainer]:
        """
        Read the images in order, skipping unusable files when asked to.

        Returns
        -------
        Iterator[SupportedContainer]
            Iterator yielding loaded image containers.

        Raises
        ------
        OSError
            If a file cannot be read or decoded and ``is_unreadable_skipped`` is False.
        ValueError
            If an image cannot be converted and ``is_unreadable_skipped`` is False.
        PIL.Image.DecompressionBombError
            If an image is too large and ``is_unreadable_skipped`` is False.
        """
        self.pending_paths.clear()
        self.skipped.clear()
        for image_path in self.paths:
            if not self.is_unreadable_skipped:
                container = self._create_container(image_path)
            else:
                # A broken file among thousands is expected input here, reported and skipped.
                # Pillow's decoders raise any error on damaged files, such as TypeError or
                # SyntaxError, not only the documented ones.
                try:
                    container = self._create_container(image_path)
                except Exception as error:
                    self._skip(image_path, error)
                    continue
            self.pending_paths.append(image_path)
            yield container

    def __len__(self) -> int:
        """
        Get number of image paths.

        Returns
        -------
        int
            Number of image file paths.
        """
        return len(self.paths)

    @staticmethod
    def _directory_images(
        directory: Path, is_recursive: bool, suffixes: frozenset[str]
    ) -> list[str]:
        candidates = directory.rglob("*") if is_recursive else directory.iterdir()
        return [
            str(candidate)
            for candidate in sorted(candidates)
            if candidate.is_file() and candidate.suffix.lower() in suffixes
        ]

    def _skip(self, image_path: str, error: Exception) -> None:
        skipped = SkippedImageFile(
            path=image_path, reason=str(error) or type(error).__name__
        )
        self.skipped.append(skipped)
        if self.warnings is not None:
            _ = self.warnings.write(f"skipping {skipped.path}: {skipped.reason}\n")

    def _create_container(self, image_path: str) -> SupportedContainer:
        """
        Create container from image path according to target format.

        Parameters
        ----------
        image_path : str
            Input image file path.

        Returns
        -------
        SupportedContainer
            Loaded image container.
        """
        match self.image_format:
            case ImageFormat.ARRAY:
                return ArrayImageContainer.from_path(
                    image_path,
                    apply_exif_orientation=self.is_exif_orientation_applied,
                    background=self.background,
                    high_bit_depth=self.high_bit_depth,
                )
            case ImageFormat.PIL:
                return PILImageContainer.from_path(
                    image_path,
                    apply_exif_orientation=self.is_exif_orientation_applied,
                    background=self.background,
                    high_bit_depth=self.high_bit_depth,
                )
            case ImageFormat.TORCH_TENSOR:
                raise NotImplementedError("TORCH_TENSOR format is not implemented yet.")
