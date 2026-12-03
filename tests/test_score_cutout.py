import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from cutout_reader import CutoutReader
from diagnostics_writer import DiagnosticsWriter
from score_cutout import score_fits, score_jpeg
from score_engine import ScoreEngine


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class ScoreCutoutTest(unittest.TestCase):
    def test_examples_keep_saved_reports_and_pixels(self):
        examples = ("arc", "ring", "border-line")
        for name in examples:
            for extension, run in (("jpg", score_jpeg), ("fits", score_fits)):
                with self.subTest(name=name, extension=extension):
                    folder = EXAMPLES / (name if extension == "jpg" else f"{name}-fits")
                    report, images = run(EXAMPLES / f"{name}.{extension}")
                    expected = json.loads((folder / "score.json").read_text())
                    self.assertEqual(json.loads(json.dumps(report)), expected)
                    self.assertEqual(set(images), {image.stem for image in folder.glob("*.png")})
                    for label, pixels in images.items():
                        with Image.open(folder / f"{label}.png") as image:
                            np.testing.assert_array_equal(pixels, np.asarray(image))

    def test_fits_nonfinite_report_has_no_diagnostic_images(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nonfinite.fits"
            fits.writeto(path, np.full((48, 48), np.nan, dtype=np.float32))
            cutout = CutoutReader().read(path)
            result = ScoreEngine().evaluate(cutout.rgb, unavailable_reason=cutout.status)
            report, images = DiagnosticsWriter().render(cutout, result)
            self.assertEqual(report["status"], "nonfinite_fits_pixels")
            self.assertIsNone(report["score"])
            self.assertEqual(report["input"]["format"], "FITS")
            self.assertEqual(images, {})

    def test_cli_writes_existing_output_format(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            result = subprocess.run(
                [sys.executable, str(ROOT / "score_cutout.py"), str(EXAMPLES / "ring.fits"),
                 "--hdu", "0", "--out", str(out)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("74.61 / 100", result.stdout)
            expected = EXAMPLES / "ring-fits"
            self.assertEqual({file.name for file in out.iterdir()}, {file.name for file in expected.iterdir()})
            self.assertEqual((out / "score.json").read_text(), (expected / "score.json").read_text())


if __name__ == "__main__":
    unittest.main()
