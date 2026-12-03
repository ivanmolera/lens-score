#!/usr/bin/env python3
"""Score one JPEG or 2D FITS cutout with the ESCOPE v0.1.38 detector."""

import argparse
from pathlib import Path

from PIL import Image

from cutout_reader import Cutout, CutoutReader
from diagnostics_writer import DiagnosticsWriter
from score_engine import ScoreEngine


def _render(cutout):
    result = ScoreEngine().evaluate(cutout.rgb, unavailable_reason=cutout.status)
    return DiagnosticsWriter().render(cutout, result)


def score(rgb):
    return _render(Cutout(rgb=rgb))


def score_jpeg(path):
    return _render(CutoutReader().read_jpeg(path))


def score_fits(path, selection=None):
    return _render(CutoutReader().read_fits(path, selection))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("--hdu", help="FITS image HDU index or extension name")
    parser.add_argument("--out", type=Path, help="empty output directory (default: <stem>_score)")
    args = parser.parse_args()
    out = args.out or Path(f"{args.cutout.stem}_score")
    try:
        cutout = CutoutReader().read(args.cutout, hdu=args.hdu)
        result = ScoreEngine().evaluate(cutout.rgb, unavailable_reason=cutout.status)
        DiagnosticsWriter().write(out, cutout, result)
    except (OSError, ValueError, ImportError, Image.DecompressionBombError) as error:
        parser.exit(2, f"{error}\n")
    points = result.report["score"]
    print(f"{points:.2f} / 100" if points is not None else f"No score: {result.report['status']}")
    print(out)
    return int(points is None)


if __name__ == "__main__":
    raise SystemExit(main())
