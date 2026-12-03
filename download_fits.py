#!/usr/bin/env python3
"""Download a Euclid Q1 MER VIS FITS cutout by object ID."""

import argparse
import csv
import io
import re
import xml.etree.ElementTree as ET
from operator import index
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from astropy.io import fits
from astropy.wcs import WCS


IRSA = "https://irsa.ipac.caltech.edu"
Q1_BUCKET = "https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/"


def exact_object_id(value):
    message = "Use a signed 64-bit integer object ID."
    try:
        number = index(value) if not isinstance(value, bool) else None
    except TypeError as error:
        raise ValueError(message) from error
    if number is None or not -(2**63) <= number < 2**63:
        raise ValueError(message)
    return number


def object_id_arg(text):
    try:
        value = int(text) if re.fullmatch(r"[+-]?[0-9]{1,19}", text) else None
        return exact_object_id(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def validate_size(size_arcsec):
    if not 1 <= size_arcsec <= 120:
        raise ValueError("--size-arcsec must be between 1 and 120.")
    return size_arcsec


def size_arg(text):
    try:
        return validate_size(float(text))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def fetch(base, params, limit=1_000_000):
    url = f"{base}?{urlencode(params)}"
    try:
        with urlopen(url, timeout=30) as response:
            body = response.read(limit + 1)
    except URLError as error:
        raise ValueError(f"{base}: {error}") from error
    if len(body) > limit:
        raise ValueError(f"Response from {base} exceeded {limit} bytes.")
    return body


def lookup_object(object_id):
    # Keep the identifier exact in both ADQL and the CSV response.
    query = ("SELECT TOP 2 object_id, ra, dec, tileid FROM euclid_q1_mer_catalogue "
             f"WHERE object_id = {object_id:d}")
    raw = fetch(f"{IRSA}/TAP/sync", {"REQUEST": "doQuery", "LANG": "ADQL",
                                    "FORMAT": "csv", "QUERY": query})
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != ["object_id", "ra", "dec", "tileid"]:
        if raw.lstrip().startswith(b"<"):
            error = ET.fromstring(raw).find(".//{*}INFO[@name='QUERY_STATUS']")
            if error is not None and error.get("value") == "ERROR":
                raise ValueError(f"IRSA catalogue query failed: {(error.text or '').strip()}")
        raise ValueError("Unexpected response from the Euclid Q1 MER catalogue.")
    rows = list(reader)
    if not rows:
        raise ValueError(f"Object ID {object_id} was not found in the Euclid Q1 MER catalogue.")
    if len(rows) != 1 or int(rows[0]["object_id"]) != object_id:
        raise ValueError("The catalogue did not return one exact match.")
    row = rows[0]
    ra, dec, tile = float(row["ra"]), float(row["dec"]), row["tileid"].strip()
    if not (0 <= ra < 360 and -90 <= dec <= 90 and re.fullmatch(r"[0-9]{9}", tile)):
        raise ValueError("Invalid coordinates or tile ID in the catalogue response.")
    return ra, dec, tile


def find_mosaic(tile):
    # List the VIS science mosaic in the public mirror; do not download it.
    prefix = f"q1/MER/{tile}/VIS/EUC_MER_BGSUB-MOSAIC-VIS_TILE{tile}-"
    root = ET.fromstring(fetch(Q1_BUCKET, {"list-type": "2", "prefix": prefix}))
    keys = [key for key in root.findall(".//{*}Contents/{*}Key") if key.text]
    matches = [key.text for key in keys if key.text.startswith(prefix) and key.text.endswith(".fits")]
    if len(matches) != 1 or root.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Expected one Q1 MER VIS mosaic for tile {tile}; found {len(matches)}.")
    return matches[0]


def fetch_cutout(mosaic, ra, dec, size):
    # Request a bounded FITS cutout, not the full mosaic.
    params = {"center": f"{ra:.10f},{dec:.10f}deg", "size": f"{size:g}arcsec", "gzip": "false"}
    return fetch(f"{IRSA}/ibe/data/euclid/{quote(mosaic, safe='/')}", params, 16 * 1024**2)


def validate_fits(body: bytes, ra: float, dec: float) -> None:
    """Verify that a 2D VIS FITS image covers the requested sky position."""
    with fits.open(io.BytesIO(body), memmap=False) as hdus:
        header = hdus[0].header
        if header.get("NAXIS") != 2 or header.get("FILTER", "").strip() != "VIS":
            raise ValueError("Expected a 2D VIS FITS image.")
        wcs = WCS(header)
        if not wcs.has_celestial:
            raise ValueError("The FITS image has no celestial WCS.")
        x, y = wcs.celestial.world_to_pixel_values(ra, dec)
        if not (0 <= x < header["NAXIS1"] and 0 <= y < header["NAXIS2"]):
            raise ValueError("The requested position is outside the returned FITS image.")
        if hdus[0].data.shape != (header["NAXIS2"], header["NAXIS1"]):
            raise ValueError("The returned FITS data do not match the header.")


def download_fits(
    object_id: int, output: str | Path | None = None, size_arcsec: float = 16.0,
) -> tuple[Path, float, float, str]:
    """Save a Q1 VIS cutout and return its path, RA and Dec in degrees, and tile ID."""
    object_id = exact_object_id(object_id)
    size_arcsec = validate_size(size_arcsec)
    out = Path(output) if output is not None else Path(f"euclid_q1_{object_id}_vis.fits")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")

    ra, dec, tile = lookup_object(object_id)
    mosaic = find_mosaic(tile)
    body = fetch_cutout(mosaic, ra, dec, size_arcsec)
    validate_fits(body, ra, dec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as file:
        file.write(body)
    return out, ra, dec, tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_id", type=object_id_arg, help="exact Euclid Q1 MER object_id")
    parser.add_argument("--size-arcsec", type=size_arg, default=16.0, help="side length, 1 to 120 arcsec (default: 16)")
    parser.add_argument("--out", type=Path, help="output FITS path (default: euclid_q1_<object_id>_vis.fits)")
    args = parser.parse_args()
    try:
        out, ra, dec, tile = download_fits(args.object_id, args.out, args.size_arcsec)
    except FileExistsError as error:
        parser.error(str(error))
    except (OSError, ValueError, ET.ParseError) as error:
        parser.exit(1, f"Download failed: {error}\n")
    print(f"Euclid Q1 {args.object_id} | RA {ra:.8f} deg | Dec {dec:.8f} deg | tile {tile}")
    print(out)


if __name__ == "__main__":
    main()
