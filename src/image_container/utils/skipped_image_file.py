from dataclasses import dataclass


@dataclass(frozen=True)
class SkippedImageFile:
    """
    An image file an `ImageIterator` could not use and skipped.

    Attributes
    ----------
    path : str
        The file.
    reason : str
        Why it was skipped, the message of the error reading it raised.
    """

    path: str
    reason: str
