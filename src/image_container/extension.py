from enum import Enum


class ImageExtension(Enum):
    """
    File extension of an image.
    """

    PNG = "png"
    JPG = "jpg"
    JPEG = "jpeg"
    TIFF = "tiff"
    TIF = "tif"
    BMP = "bmp"
    HEIC = "heic"
    HEIF = "heif"
    GIF = "gif"
    WEBP = "webp"
    AVIF = "avif"

    @property
    def suffix(self) -> str:
        """
        Return the lowercase file suffix, such as ``".png"``.

        Returns
        -------
        str
            The suffix with its leading dot.
        """
        return f".{self.value}"

    @property
    def is_lossless(self) -> bool:
        """
        Return whether the extension is treated as lossless by default.

        Returns
        -------
        bool
            True when the extension is commonly used with lossless encoding.
        """
        match self:
            case (
                ImageExtension.PNG
                | ImageExtension.TIFF
                | ImageExtension.TIF
                | ImageExtension.BMP
                | ImageExtension.GIF
            ):
                return True
            case (
                ImageExtension.JPG
                | ImageExtension.JPEG
                | ImageExtension.HEIC
                | ImageExtension.HEIF
                | ImageExtension.WEBP
                | ImageExtension.AVIF
            ):
                return False

    @property
    def is_transparency_supported(self) -> bool:
        """
        Return whether the extension commonly supports transparency.

        Returns
        -------
        bool
            True when alpha/transparency is commonly supported.
        """
        match self:
            case (
                ImageExtension.PNG
                | ImageExtension.GIF
                | ImageExtension.HEIC
                | ImageExtension.HEIF
                | ImageExtension.WEBP
                | ImageExtension.AVIF
            ):
                return True
            case (
                ImageExtension.JPG
                | ImageExtension.JPEG
                | ImageExtension.TIFF
                | ImageExtension.TIF
                | ImageExtension.BMP
            ):
                return False
