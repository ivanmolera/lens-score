"""Prepare JPEG and FITS cutouts for scoring."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


MAX_PIXELS = 10_000_000
FITS_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz", ".fits.fz", ".fz")


@dataclass(slots=True)
class Cutout:
    rgb: np.ndarray | None = None
    status: str | None = None
    metadata: dict | None = None
    preview: np.ndarray | None = None


class CutoutReader:
    def read(self, path: str | Path, hdu: str | None = None) -> Cutout:
        """Read a cutout and prepare the RGB pixels used by the detector."""
        path = Path(path)
        if path.name.lower().endswith(FITS_SUFFIXES):
            return self.read_fits(path, hdu)
        if hdu is not None:
            raise ValueError("--hdu is only for FITS input.")
        return self.read_jpeg(path)

    def read_jpeg(self, path: str | Path) -> Cutout:
        with Image.open(path) as image:
            if image.format != "JPEG":
                raise ValueError("Expected a JPEG cutout.")
            if image.width * image.height > MAX_PIXELS:
                return Cutout(status="image_too_large")
            return Cutout(rgb=np.asarray(image.convert("RGB")))

    def read_fits(self, path: str | Path, selection: str | None = None) -> Cutout:
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdus:
            image_indices = [i for i, hdu in enumerate(hdus)
                             if hdu.is_image and hdu.header.get("NAXIS") == 2 and all(hdu.shape)]
            if selection is None:
                if len(image_indices) != 1:
                    raise ValueError(f"Expected one 2D FITS image; found HDUs {image_indices}. Select --hdu.")
                index = image_indices[0]
            else:
                key = int(selection) if selection.isdecimal() else selection
                try:
                    index = hdus.index_of(key)
                except (KeyError, IndexError) as error:
                    raise ValueError(f"FITS HDU not found: {selection}") from error
                if index not in image_indices:
                    raise ValueError(f"HDU {selection} is not a nonempty 2D image.")
            hdu = hdus[index]
            metadata = {"format": "FITS", "hdu": index, "extension": hdu.name,
                        "filter": hdu.header.get("FILTER"), "bunit": hdu.header.get("BUNIT"),
                        "shape_yx": list(hdu.shape), "stretch": "arcsinh", "q": 100,
                        "clip_percentile": 99.85, "flip_y_for_display": True}
            if math.prod(hdu.shape) > MAX_PIXELS:
                return Cutout(status="image_too_large", metadata=metadata)
            flux = hdu.data
            if not np.isfinite(flux).all():
                return Cutout(status="nonfinite_fits_pixels", metadata=metadata)

        # Apply the Galaxy Zoo VIS display recipe without resampling.
        dtype = np.float32 if flux.dtype.itemsize <= 4 else np.float64
        stretch = np.arcsinh(flux.astype(dtype, copy=False) * 100)
        stretch = np.clip(stretch, 0, np.percentile(stretch, 99.85))
        low, high = stretch.min(), stretch.max()
        if not np.isfinite(high) or low == high:
            return Cutout(status="insufficient_contrast", metadata=metadata)
        gray = (255 * ((stretch + low) / (low + high))).astype(np.uint8)[::-1]
        return Cutout(rgb=cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), metadata=metadata, preview=gray)
