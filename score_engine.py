"""Measure and score visual evidence in an RGB cutout."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


VERSION = "curve-aware-visual-evidence-4"
ARC_WEIGHTS = (0.16853350400924683, 0.09369231760501862, 0.1661592572927475,
               0.19052448868751526, 0.381090372800827)


def unit(x):
    return float(np.clip(x, 0.0, 1.0))


def estimate_center(gray, x, y, scale):
    h, w = gray.shape
    prior = np.exp(-((x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2)
                   / (2 * (0.18 * scale) ** 2))
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(1.5, 0.022 * scale))
    py, px = np.unravel_index(np.argmax(smooth * prior), gray.shape)
    nearby = (x - px) ** 2 + (y - py) ** 2 < (0.08 * scale) ** 2
    weights = np.maximum(smooth - np.percentile(smooth[nearby], 35), 0.0) * nearby
    total = float(weights.sum())
    return (float((weights * x).sum() / total), float((weights * y).sum() / total)) if total else (float(px), float(py))


def border_lines(gray, scale):
    h, w = gray.shape
    edges = cv2.Canny((gray * 255).astype(np.uint8), 70, 150)
    candidates = cv2.HoughLinesP(
        edges, 1, np.pi / 180, max(12, int(0.13 * scale)),
        minLineLength=int(0.50 * scale), maxLineGap=max(2, int(0.06 * scale)),
    )
    if candidates is None:
        return []

    def near(x, y):
        return min(x, y, w - 1 - x, h - 1 - y) < 0.07 * scale

    lines = []
    for x1, y1, x2, y2 in candidates.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        a, b = near(x1, y1), near(x2, y2)
        if not length or not ((a and b) or (length >= 0.68 * scale and (a or b))):
            continue
        t = np.linspace(0.1, 0.9, max(24, int(length)))
        x, y = x1 + t * dx, y1 + t * dy
        nx, ny = -dy / length, dx / length

        def sample(offset):
            xi = np.clip(np.rint(x + offset * nx).astype(int), 0, w - 1)
            yi = np.clip(np.rint(y + offset * ny).astype(int), 0, h - 1)
            return gray[yi, xi]

        ridge = np.maximum.reduce([sample(-1), sample(0), sample(1)])
        contrast = ridge - 0.5 * (sample(-5) + sample(5))
        if np.median(contrast) > 0.18 and np.mean(contrast > 0.08) > 0.75:
            lines.append(tuple(map(int, (x1, y1, x2, y2))))
    return sorted(lines, key=lambda a: math.hypot(a[2] - a[0], a[3] - a[1]), reverse=True)[:12]


def measure(x, y, residual, center, threshold, inner, outer):
    """Measure one connected region, returning its shape and score or None.

    x and y hold the region's pixel coordinates. center is the estimated
    object center, threshold is the residual cutoff, and inner and outer
    bound the allowed median distance from the center, in pixels.
    """
    h, w = residual.shape
    # Reject regions close to the image edge or covering more than 8% of it.
    if min(x.min(), y.min(), w - 1 - x.max(), h - 1 - y.max()) <= 1 or len(x) > 0.08 * h * w:
        return None
    points = np.column_stack((x, y)).astype(np.float64)
    centroid = points.mean(axis=0)
    offsets = points - center
    dx, dy = offsets.T
    radius = float(np.median(np.hypot(dx, dy)))
    if not inner <= radius <= outer:
        return None

    # The covariance gives the major axis and variances along and across it.
    eig, vectors = np.linalg.eigh(np.cov(points - centroid, rowvar=False))
    eig = np.maximum(eig, 1e-6)
    elongation = float(np.sqrt(eig.max() / eig.min()))
    radial = centroid - center
    centroid_radius = float(np.linalg.norm(radial))
    # Compare the major axis with the tangent at the centroid, ignoring sign.
    tangent = np.array([-radial[1], radial[0]]) / max(centroid_radius, 1e-6)
    alignment = float(abs(np.dot(vectors[:, np.argmax(eig)], tangent)))

    # Measure radial scatter relative to the mean and residual flux relative to the cutoff.
    radii = np.linalg.norm(offsets, axis=1)
    cv = float(np.std(radii) / max(float(np.mean(radii)), 1e-6))
    strength = float(np.mean(residual[y, x]) / max(threshold, 0.01))

    # Angular span excludes the largest gap between successive pixel angles.
    angles = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    ordered = np.sort(angles)
    span = float(np.degrees(2 * np.pi - np.diff(np.r_[ordered, ordered[0] + 2 * np.pi]).max()))
    # Count occupied 10-degree bins and the longest run, allowing wraparound at zero.
    occupied = np.bincount((angles * 36 / (2 * np.pi)).astype(int) % 36, minlength=36) > 0
    run = longest = 0
    for present in np.tile(occupied, 2):
        run = run + 1 if present else 0
        longest = max(run, longest)
    covered, contiguous = int(occupied.sum()), min(longest, 36)

    # Scale the five arc features to [0, 1] before combining them with the arc weights.
    coherence, contrast = unit(1 - cv / 0.30), unit((strength - 1) / 2)
    features = (unit((alignment - 0.45) / 0.55), unit((elongation - 1) / 2.5),
                unit((span - 8) / 52), coherence, contrast)
    arc_score = sum(f * weight for f, weight in zip(features, ARC_WEIGHTS))
    # A curved region can have a centroid inside the inner radius even when its pixels lie farther out.
    accepted = inner <= centroid_radius <= outer and alignment >= 0.55 and elongation >= 1.25 and span >= 10 and cv <= 0.35
    recovered = (centroid_radius < inner and covered >= 6 and contiguous >= 5 and len(x) >= 12
                 and cv <= 0.18 and strength >= 1.25 and alignment >= 0.75 and elongation >= 1.25)
    arc_allowed = recovered or (accepted and (covered < 6 or cv <= 0.18))
    # The arc-like label requires stronger geometric and contrast evidence.
    arc_like = arc_allowed and contiguous >= 4 and span >= 30 and alignment >= 0.75 and cv <= 0.18 and strength >= 1.15

    # Ring scoring uses angular coverage and continuity instead of axis alignment.
    ring_score = None
    if len(x) >= 24 and radius >= 1.12 * inner and covered >= 20 and contiguous >= 14 and cv <= 0.18 and strength >= 1.25:
        ring_score = sum((0.35 * unit(covered / (0.80 * 36)), 0.30 * coherence,
                          0.20 * contrast, 0.15 * unit(contiguous / (0.75 * 36))))
    # Prefer the ring score if the arc label is ineligible or the ring scores higher.
    if ring_score is not None and (not arc_like or ring_score > arc_score):
        shape, score = "Ring-like", ring_score
    elif arc_allowed:
        shape, score = ("Arc-like" if arc_like else "Other"), arc_score
    else:
        return None
    return dict(shape=shape, centroid_x=float(centroid[0]), centroid_y=float(centroid[1]),
                radius_px=radius, angular_span_deg=span, angular_coverage_deg=10.0 * covered,
                contiguous_coverage_deg=10.0 * contiguous, tangential_alignment=alignment,
                elongation=elongation, radial_cv=cv, contrast_ratio=strength, component_score=score)


def pair_agreement(regions, center):
    arcs = [r for r in regions if r["shape"] == "Arc-like"]
    best = 0.0
    for i, a in enumerate(arcs):
        for b in arcs[i + 1:]:
            angle_a, angle_b = (math.atan2(r["centroid_y"] - center[1], r["centroid_x"] - center[0])
                                for r in (a, b))
            separation = abs((angle_a - angle_b + math.pi) % (2 * math.pi) - math.pi)
            ra, rb = a["radius_px"], b["radius_px"]
            gap = abs(ra - rb) / max(ra, rb, 1.0)
            best = max(best, unit((math.degrees(separation) - 25) / 100) * unit(1 - gap / 0.4))
    return best


@dataclass(slots=True)
class Segmentation:
    binary: np.ndarray
    artifacts: np.ndarray
    labels: np.ndarray
    retained_labels: tuple[int, ...]
    line_width: int


@dataclass(slots=True)
class ScoreResult:
    report: dict
    segmentation: Segmentation | None = None

    @classmethod
    def unscored(cls, status: str):
        return cls({"version": VERSION, "score": None, "status": status})


def _measure_regions(binary, residual, center, threshold, inner, outer):
    h, w = binary.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    regions = []
    min_area = max(4, round(0.0002 * h * w))
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            y, x = np.where(labels == label)
            region = measure(x, y, residual, center, threshold, inner, outer)
            if region:
                regions.append(dict(region, label=label))
    return labels, regions


def _rank_regions(regions, center):
    # Drop distant non-curves only when a qualifying curve supplies a radius.
    curve_types = {"Arc-like", "Ring-like"}
    anchor = min((r["radius_px"] for r in regions if r["shape"] in curve_types
                  and r["component_score"] >= 0.60 and r["contiguous_coverage_deg"] >= 60), default=None)
    before = len(regions)
    if anchor is not None:
        regions = [r for r in regions if r["shape"] in curve_types or r["radius_px"] <= 1.6 * anchor]
    excluded = before - len(regions)
    regions.sort(key=lambda r: -r["component_score"])

    # Keep the stronger of the region pool and the dominant curve.
    geometry = pair_agreement(regions[:6], center)
    parts = [80 * regions[0]["component_score"] if regions else 0.0,
             15 * regions[1]["component_score"] if len(regions) > 1 else 0.0, 5 * geometry]
    basis = "region_pool"
    curve = next((r for r in regions if r["shape"] in curve_types), None)
    if curve is not None and 95 * curve["component_score"] > sum(parts):
        regions.remove(curve)
        regions.insert(0, curve)
        parts, basis = [95 * curve["component_score"], 0.0, 0.0], "single_curve"

    regions = regions[:6]
    retained_labels = tuple(region.pop("label") for region in regions)
    for position, region in enumerate(regions):
        region["region_contribution_points"] = parts[position] if position < 2 else 0.0
    return retained_labels, dict(
        score=min(100.0, sum(parts)), score_basis=basis, pair_agreement=geometry,
        radial_reference_radius_px=anchor, radial_excluded_count=excluded, regions=regions,
        contributions=dict(zip(("best_region", "second_region", "multi_region_geometry"), parts)),
    )


class ScoreEngine:
    def evaluate(self, rgb: np.ndarray | None, *, unavailable_reason: str | None = None) -> ScoreResult:
        """Calculate the score and retain region labels for later rendering."""
        if rgb is None:
            if unavailable_reason is None:
                raise ValueError("No RGB image or unavailable reason was provided.")
            return ScoreResult.unscored(unavailable_reason)
        h, w = rgb.shape[:2]
        scale = min(h, w)
        if scale < 48:
            return ScoreResult.unscored("insufficient_resolution")

        # Normalize grayscale, estimate the center and threshold the positive residual.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        low, high = np.percentile(gray, [1.0, 99.5])
        if high - low < 4:
            return ScoreResult.unscored("insufficient_contrast")
        gray = np.clip((gray - low) / (high - low), 0.0, 1.0)
        yy, xx = np.mgrid[:h, :w]
        center = estimate_center(gray, xx, yy, scale)
        inner, outer = 0.09 * scale, 0.46 * scale
        distance = np.hypot(xx - center[0], yy - center[1])
        annulus = (inner <= distance) & (distance <= outer)
        smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(4.0, 0.055 * scale))
        residual = np.maximum(gray - smooth, 0.0)
        reference = residual[annulus]
        if not reference.size:
            return ScoreResult.unscored("empty_annulus")
        median = float(np.median(reference))
        noise = float(1.4826 * np.median(np.abs(reference - median)))
        threshold = max(float(np.percentile(reference, 91)), median + 2.5 * noise, 0.04)
        binary = ((residual > threshold) & annulus).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        # Mask border-supported bright lines before grouping 8-connected pixels.
        lines = border_lines(gray, scale)
        artifacts = np.zeros((h, w), dtype=np.uint8)
        stroke = max(2, round(0.018 * scale))
        for x1, y1, x2, y2 in lines:
            cv2.line(artifacts, (x1, y1), (x2, y2), 255, stroke, cv2.LINE_AA)
        binary[artifacts > 0] = 0
        labels, regions = _measure_regions(binary, residual, center, threshold, inner, outer)
        retained_labels, metrics = _rank_regions(regions, center)
        report = dict(
            version=VERSION, score=metrics["score"], status="exploratory_visual_only", center=center,
            score_basis=metrics["score_basis"], residual_threshold=threshold,
            pair_agreement=metrics["pair_agreement"], radial_reference_radius_px=metrics["radial_reference_radius_px"],
            radial_excluded_count=metrics["radial_excluded_count"], artifact_lines=lines,
            regions=metrics["regions"], contributions=metrics["contributions"],
        )
        return ScoreResult(report, Segmentation(binary, artifacts, labels, retained_labels, stroke))
