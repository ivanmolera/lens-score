# ESCOPE: score a JPEG or FITS cutout

This tool applies the **visual scoring algorithm** from ESCOPE v0.1.38
(`curve-aware-visual-evidence-4`). The score is not a lensing probability.

## Usage

From this directory, using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python score_cutout.py examples/arc.jpg --out jpeg_test
python score_cutout.py examples/arc.fits --out fits_test
```

Without `--out`, the script creates `<input_stem>_score` in the current
directory. Use an empty or new directory for each run. A score of zero is a
valid result; `"score": null` means the script could not calculate a score, and
the status explains why.

For FITS input, use a cutout of the VIS science image, not the weight map or
the PSF. If the file contains several 2D images, select the appropriate HDU
by index or extension name, for example `--hdu 1` or `--hdu SCI`. The script
rejects FITS images with non-finite pixel values rather than filling them in
and risking artificial structures.

The script follows the catalogue's
[VIS-only display recipe](https://github.com/mwalmsley/bulk-euclid-cutouts/blob/main/bulk_euclid/utils/morphology_utils_ou_mer.py):
`arcsinh(100 * flux)`, clipping at the 99.85th percentile, conversion to 8 bits
and a vertical flip to match the JPEG orientation. It passes the resulting
image to the same detector without JPEG compression. It neither resamples
the image nor fits a lens model to the FITS flux.

## Outputs

| File | Contents |
|---|---|
| `score.json` | Score from 0 to 100, status, estimated center, region measurements and line segments in pixel coordinates. |
| `input.png` | The 8-bit image passed to the detector, when FITS input can be prepared. |
| `overlay.png` | Red: reported regions. Yellow: estimated center. Cyan: radius guide for region 1. Orange: masked lines. |
| `segmentation.png` | Candidate pixels after thresholding, morphological closing and line masking, before region filtering. |
| `regions.png` | Pixels in reported regions, including regions that contribute zero points. |
| `artifacts.png` | Pixels excluded by the local detector for long, bright lines. |

The cyan circle is centered on the yellow cross. Its radius is the median
distance, in pixels, from that center to the pixels in region 1
(`regions[0].radius_px` in the JSON report). It is a visual guide, not an
estimate of the Einstein radius.

## How the masks are produced

1. **Normalize the image.** Convert to grayscale and scale the contrast between the 1st and 99.5th percentiles to `[0, 1]`.
2. **Estimate the center.** Smooth the image, favor bright pixels near the cutout center, and refine the peak with a local brightness-weighted centroid.
3. **Isolate residuals.** Subtract a Gaussian-smoothed copy and keep positive residuals in an annulus around the estimated center.
4. **Build the candidate mask.** Threshold the annular residuals and close small gaps with a `3 x 3` elliptical kernel.
5. **Remove straight-line artifacts.** Use Canny and Hough to find long, bright, border-supported lines. Save them in `artifacts.png` and the remaining candidate pixels in `segmentation.png`.
6. **Measure the regions.** Group candidate pixels using 8-connectivity and measure each region's shape, geometry and contrast.
7. **Save the reported regions.** Filter and rank the regions, then save up to six in `regions.png`.

## How the region weights were learned

1. **Keep the detector fixed.** An earlier detector measured five normalized features in up to six regions per Euclid Q1 VIS-only JPEG. Training changed the weights, not the masks.
2. **Use labels at the cutout level.** Grades A and B were positive references, and `Unknown` objects were treated as *unlabeled*, not as non-lenses. Grade C was evaluated separately. Of the 4,416 sampled cutouts, 3,784 were evaluable; the fitting split used 172 A/B references and 1,518 unlabeled objects.
3. **Fit and select the weights.** Fit five non-negative weights summing to one using [positive-unlabeled learning](https://proceedings.neurips.cc/paper_files/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html). Select by validation average precision, then evaluate on a held-out test set.

| Feature | Learned weight | What it measures |
|---|---:|---|
| Tangential alignment | 17% | How closely the region's major axis follows the tangent around the estimated center. |
| Elongation | 9% | How much longer the region is along its major axis than across it. |
| Angular span | 17% | How much of the angle around the center the region spans. |
| Radial coherence | 19% | How consistently the region's pixels lie at a similar distance from the center. |
| Residual contrast | 38% | How bright the region's mean residual is relative to the detection threshold. |

Percentages are rounded for display only. The code uses the full-precision weights.

## How regions contribute to the final score

The current detector uses the learned weights for `Arc-like` and `Other` regions. It scores `Ring-like` regions separately using fixed weights: **35% angular coverage, 30% radial coherence, 20% residual contrast, and 15% angular continuity**.

The final score takes the higher of two results: **up to 80 points** from the highest-scoring region, **15** from the second, and **5** for geometric agreement between arcs; or **up to 95 points** from the strongest arc or ring alone.

## Examples

The JPEGs come from the [Euclid Q1 visual morphology release](https://zenodo.org/records/15106473)
(CC BY 4.0). The FITS cutouts come from the Q1 MER VIS mosaics via
[IRSA IBE](https://irsa.ipac.caltech.edu/ibe/cutouts.html). They were cropped
to the same pixel grid as the corresponding JPEGs, without interpolation and
with their WCS preserved. The download URLs, coordinates and exact crop bounds
are recorded in [fits_provenance.json](examples/fits_provenance.json).

| Example | Object ID | Score (JPEG / FITS) | Detector output |
|---|---|---:|---|
| Arc ([JPEG](examples/arc.jpg), [FITS](examples/arc.fits)) | `-636381546474267847` | 70.30 / 70.87 | Two `Arc-like` regions in both. |
| Ring ([JPEG](examples/ring.jpg), [FITS](examples/ring.fits)) | `-535621262280129063` | 74.71 / 74.61 | One `Ring-like` region in both. |
| Border line ([JPEG](examples/border-line.jpg), [FITS](examples/border-line.fits)) | `-584626836513332298` | 0.00 / 0.00 | Two line segments in the JPEG and one in the FITS; no retained regions in either. |

![Side-by-side comparison of JPEG and FITS cutouts, annotated images, and masks](jpeg_fits_comparison.png)

The labels describe the detector output; they do not confirm gravitational
lensing.

## Code structure

`score_cutout.py` is the command-line entry point. It calls three components:

- `CutoutReader.read()` prepares the pixels from a JPEG or FITS file.
- `ScoreEngine.evaluate()` takes RGB pixels and returns the score, region
  measurements and segmentation data without opening or writing files.
- `DiagnosticsWriter.write()` saves the JSON, annotated image and masks.
  Use `render()` to obtain the same diagnostics in memory.

The `score_jpeg()` and `score_fits()` functions in `score_cutout.py` are still
available for Python callers. Run all offline tests with
`python -m unittest discover -s tests`.

## Download a FITS by object ID

This work has made use of the Quick Release (Q1) data from the Euclid mission
of the European Space Agency (ESA). See the [Q1 release paper](https://doi.org/10.1051/0004-6361/202554610)
and the IRSA data records for the [MER mosaics](https://doi.org/10.26131/IRSA601)
and the [MER catalogue](https://doi.org/10.26131/IRSA602).

```bash
python download_fits.py -535621262280129063 --size-arcsec 16 --out ring.fits
python score_cutout.py ring.fits --out ring_score
```

The downloader resolves the exact object ID in the public
[Euclid Q1 MER catalogue](https://irsa.ipac.caltech.edu/data/Euclid/docs/overview_q1.html),
locates the VIS science mosaic in the
[public Q1 mirror](https://registry.opendata.aws/euclid-q1/) and requests only
the cutout from [IRSA IBE](https://irsa.ipac.caltech.edu/ibe/cutouts.html).
It requires internet access but no account or API key. It supports Q1 object
IDs, including negative IDs, not DR1 IDs.

The default side length is 16 arcsec. Without `--out`, the file is named
`euclid_q1_<object_id>_vis.fits`. Existing files are not overwritten. The
download is centered on the catalogue coordinates; its footprint does not
necessarily match that of a published morphology JPEG.

You can also call the downloader from Python or a notebook:

```python
from download_fits import download_fits

path, ra_deg, dec_deg, tile_id = download_fits(-535621262280129063, "ring.fits", size_arcsec=16)
```

To validate a local FITS without making a network request, call
`validate_fits(path.read_bytes(), ra_deg, dec_deg)` from the same module.
