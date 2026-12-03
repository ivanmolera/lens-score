"""Render and write score reports, overlays and masks."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cutout_reader import Cutout
from score_engine import ScoreResult, Segmentation


class DiagnosticsWriter:
    def render(self, cutout: Cutout, result: ScoreResult) -> tuple[dict, dict[str, np.ndarray]]:
        """Return the report and diagnostic images without writing to disk."""
        report = result.report.copy()
        images = {}
        if result.segmentation is not None:
            if cutout.rgb is None:
                raise ValueError("An RGB cutout is required to render segmentation.")
            images = self._render_masks(cutout.rgb, report, result.segmentation)
        if cutout.metadata is not None:
            report["input"] = cutout.metadata
        if cutout.preview is not None:
            images["input"] = cutout.preview
        return report, images

    def write(self, output: str | Path, cutout: Cutout, result: ScoreResult) -> None:
        report, images = self.render(cutout, result)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError(f"Output directory is not empty: {output}")
        (output / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name, image in images.items():
            Image.fromarray(image).save(output / f"{name}.png")

    @staticmethod
    def _render_masks(rgb: np.ndarray, report: dict, segmentation: Segmentation) -> dict[str, np.ndarray]:
        h, w = rgb.shape[:2]
        overlay = rgb.copy()
        scored = np.zeros((h, w), dtype=np.uint8)
        regions = report["regions"]
        for position, (label, region) in enumerate(zip(segmentation.retained_labels, regions, strict=True), start=1):
            pixels = segmentation.labels == label
            scored[pixels] = 255
            overlay[pixels] = 0.45 * overlay[pixels] + 0.55 * np.array([255, 55, 55])
            x = min(w - 10, max(1, int(region["centroid_x"]) + 3))
            y = min(h - 2, max(9, int(region["centroid_y"]) - 3))
            cv2.putText(overlay, str(position), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        center = tuple(round(v) for v in report["center"])
        cv2.drawMarker(overlay, center, (255, 230, 0), cv2.MARKER_CROSS, 11, 1)
        if regions:
            cv2.circle(overlay, center, round(regions[0]["radius_px"]), (0, 220, 220), 1, cv2.LINE_AA)
        for x1, y1, x2, y2 in report["artifact_lines"]:
            cv2.line(overlay, (x1, y1), (x2, y2), (255, 165, 0), segmentation.line_width, cv2.LINE_AA)

        return {"overlay": overlay, "segmentation": 255 * segmentation.binary,
                "artifacts": (segmentation.artifacts > 0).astype(np.uint8) * 255,
                "regions": scored}
