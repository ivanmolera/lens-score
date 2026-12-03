import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from astropy.io import fits

from download_fits import download_fits, validate_fits


OBJECT_ID = -535621262280129063
RA, DEC, TILE = 53.56212626, -28.01290638, "102044186"
FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "ring.fits"


class DownloadFitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = FIXTURE.read_bytes()

    def test_validate_local_vis_cutout(self):
        validate_fits(self.body, RA, DEC)

    def test_reject_outside_position(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_fits(self.body, RA + 1, DEC)

    def test_reject_non_vis_image(self):
        buffer = io.BytesIO()
        with fits.open(io.BytesIO(self.body)) as hdus:
            hdus[0].header["FILTER"] = "NIR-Y"
            hdus.writeto(buffer)
        with self.assertRaisesRegex(ValueError, "2D VIS"):
            validate_fits(buffer.getvalue(), RA, DEC)

    def test_download_workflow_with_mocked_http(self):
        key = f"q1/MER/{TILE}/VIS/EUC_MER_BGSUB-MOSAIC-VIS_TILE{TILE}-test.fits"
        catalogue = f"object_id,ra,dec,tileid\n{OBJECT_ID},{RA},{DEC},{TILE}\n".encode()
        listing = (f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                   f"<IsTruncated>false</IsTruncated><Contents><Key>{key}</Key></Contents>"
                   "</ListBucketResult>").encode()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "cutouts" / "ring.fits"
            with patch("download_fits.fetch", side_effect=[catalogue, listing, self.body]) as fetch:
                self.assertEqual(download_fits(OBJECT_ID, output), (output, RA, DEC, TILE))
            self.assertEqual(output.read_bytes(), self.body)
            catalogue_call, mirror_call, cutout_call = fetch.call_args_list
            self.assertTrue(catalogue_call.args[1]["QUERY"].endswith(str(OBJECT_ID)))
            self.assertTrue(key.startswith(mirror_call.args[1]["prefix"]))
            self.assertTrue(cutout_call.args[0].endswith(key))
            self.assertEqual(cutout_call.args[1]["size"], "16arcsec")

    def test_invalid_fits_is_not_saved(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "bad.fits"
            with (
                patch("download_fits.lookup_object", return_value=(RA + 1, DEC, TILE)),
                patch("download_fits.find_mosaic", return_value="q1/image.fits"),
                patch("download_fits.fetch_cutout", return_value=self.body),
                self.assertRaisesRegex(ValueError, "outside"),
            ):
                download_fits(OBJECT_ID, out)
            self.assertFalse(out.exists())

    def test_no_network_for_invalid_request_or_existing_file(self):
        with patch("download_fits.fetch") as fetch:
            with self.assertRaisesRegex(ValueError, "64-bit"):
                download_fits(float(OBJECT_ID))
            with self.assertRaisesRegex(ValueError, "between 1 and 120"):
                download_fits(OBJECT_ID, size_arcsec=float("nan"))
            with self.assertRaises(FileExistsError):
                download_fits(OBJECT_ID, FIXTURE)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
