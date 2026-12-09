"""Secure image validation, EXIF stripping, resizing, and compression."""

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_TYPES: dict[str, str] = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}

FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

MAX_DIMENSION_PX = 1024


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security, type, or size validation."""


@dataclass(frozen=True)
class ProcessedImage:
    """Normalized image payload ready for Gemini inspection and storage."""

    data: bytes
    content_type: str
    sha256: str
    width: int
    height: int


def process_uploaded_image(
    raw_bytes: bytes,
    declared_content_type: str | None,
    max_bytes: int = 5 * 1024 * 1024,
) -> ProcessedImage:
    """Validate, EXIF-strip, resize, and compress an uploaded image.

    Rejects empty payloads, files exceeding max_bytes, unsupported MIME types,
    corrupted images, and content-type spoofing where actual image bytes do not
    match allowed formats.
    """
    if not raw_bytes:
        raise ImageValidationError("Uploaded image is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    normalized_mime = (declared_content_type or "").split(";")[0].strip().lower()
    if normalized_mime not in ALLOWED_IMAGE_TYPES:
        raise ImageValidationError(
            "Unsupported image type. Allowed types: JPEG, PNG, WEBP."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_format = (img.format or "").upper()
            if detected_format not in FORMAT_TO_MIME:
                raise ImageValidationError(
                    "Invalid image content. Only JPEG, PNG, and WEBP are permitted."
                )
            expected_format = ALLOWED_IMAGE_TYPES[normalized_mime]
            if detected_format != expected_format:
                raise ImageValidationError(
                    "Image bytes do not match the declared Content-Type."
                )

            # Apply EXIF orientation before stripping metadata
            oriented = ImageOps.exif_transpose(img)
            oriented.thumbnail(
                (MAX_DIMENSION_PX, MAX_DIMENSION_PX), Image.Resampling.LANCZOS
            )

            out_buffer = io.BytesIO()
            if detected_format == "JPEG":
                rgb = oriented.convert("RGB")
                rgb.save(out_buffer, format="JPEG", quality=82, optimize=True)
                out_mime = "image/jpeg"
            elif detected_format == "WEBP":
                rgba_or_rgb = (
                    oriented.convert("RGBA")
                    if "A" in oriented.getbands()
                    else oriented.convert("RGB")
                )
                rgba_or_rgb.save(out_buffer, format="WEBP", quality=82, method=4)
                out_mime = "image/webp"
            else:
                # Re-encode PNG without EXIF/ancillary text chunks
                clean_png = (
                    oriented.convert("RGBA")
                    if "A" in oriented.getbands()
                    else oriented.convert("RGB")
                )
                clean_png.save(out_buffer, format="PNG", optimize=True)
                out_mime = "image/png"

            compressed = out_buffer.getvalue()
            width, height = oriented.size
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is not a valid image.") from exc

    digest = hashlib.sha256(compressed).hexdigest()
    return ProcessedImage(
        data=compressed,
        content_type=out_mime,
        sha256=digest,
        width=width,
        height=height,
    )

