"""Measure and score visual evidence in an RGB cutout."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


VERSION = "curve-aware-visual-evidence-4"

# Image preparation and residual segmentation.
MIN_IMAGE_SIDE_PX = 48
GRAY_CLIP_PERCENTILES = (1.0, 99.5)
MIN_GRAY_CONTRAST = 4
INNER_RADIUS_FRACTION = 0.09
OUTER_RADIUS_FRACTION = 0.46
RESIDUAL_MIN_SMOOTH_SIGMA_PX = 4.0
RESIDUAL_SMOOTH_SIGMA_FRACTION = 0.055
RESIDUAL_CUTOFF_PERCENTILE = 91
MAD_TO_SIGMA = 1.4826
RESIDUAL_NOISE_MULTIPLIER = 2.5
MIN_RESIDUAL_CUTOFF = 0.04
CLOSING_KERNEL_SIZE = (3, 3)
REGION_CONNECTIVITY = 8
MIN_REGION_AREA_PX = 4
MIN_REGION_AREA_FRACTION = 0.0002

# Center estimation.
CENTER_PRIOR_SIGMA_FRACTION = 0.18
CENTER_MIN_SMOOTH_SIGMA_PX = 1.5
CENTER_SMOOTH_SIGMA_FRACTION = 0.022
CENTER_LOCAL_RADIUS_FRACTION = 0.08
CENTER_BACKGROUND_PERCENTILE = 35

# Border-line detection and masking.
CANNY_THRESHOLDS = (70, 150)
HOUGH_DISTANCE_STEP_PX = 1
HOUGH_ANGLE_STEP_RAD = np.pi / 180
HOUGH_MIN_VOTES = 12
HOUGH_VOTE_FRACTION = 0.13
MIN_LINE_LENGTH_FRACTION = 0.50
HOUGH_MAX_GAP_FLOOR_PX = 2
LINE_GAP_FRACTION = 0.06
LINE_BORDER_MARGIN_FRACTION = 0.07
MIN_SINGLE_BORDER_LINE_FRACTION = 0.68
LINE_SAMPLE_INTERVAL = (0.1, 0.9)
MIN_LINE_SAMPLES = 24
LINE_RIDGE_OFFSETS_PX = (-1, 0, 1)
LINE_BACKGROUND_OFFSET_PX = 5
MIN_LINE_MEDIAN_CONTRAST = 0.18
LINE_SAMPLE_CONTRAST_CUTOFF = 0.08
MIN_LINE_CONTRAST_FRACTION = 0.75
MAX_ARTIFACT_LINES = 12
MIN_ARTIFACT_WIDTH_PX = 2
ARTIFACT_WIDTH_FRACTION = 0.018

# Region measurements and feature scaling.
REGION_BORDER_MARGIN_PX = 1
MAX_REGION_AREA_FRACTION = 0.08
MIN_AXIS_VARIANCE = 1e-6
RADIAL_NORMALIZATION_FLOOR = 1e-6
RESIDUAL_RATIO_FLOOR = 0.01
ANGULAR_BIN_COUNT = 36
ANGULAR_BIN_DEG = 360.0 / ANGULAR_BIN_COUNT
ALIGNMENT_FEATURE_BASELINE = 0.45
ALIGNMENT_FEATURE_RANGE = 0.55
ELONGATION_FEATURE_BASELINE = 1
ELONGATION_FEATURE_RANGE = 2.5
SPAN_FEATURE_BASELINE_DEG = 8
SPAN_FEATURE_RANGE_DEG = 52
RADIAL_CV_FEATURE_LIMIT = 0.30
CONTRAST_FEATURE_BASELINE = 1
CONTRAST_FEATURE_RANGE = 2

# Learned weights for Arc-like and Other regions, not for rings or cutout aggregation.
ARC_TANGENTIAL_ALIGNMENT_WEIGHT = 0.16853350400924683
ARC_ELONGATION_WEIGHT = 0.09369231760501862
ARC_ANGULAR_SPAN_WEIGHT = 0.1661592572927475
ARC_RADIAL_COHERENCE_WEIGHT = 0.19052448868751526
ARC_RESIDUAL_CONTRAST_WEIGHT = 0.381090372800827

# Region acceptance and shape classification.
MIN_REGION_ALIGNMENT = 0.55
MIN_REGION_ELONGATION = 1.25
MIN_REGION_SPAN_DEG = 10
MAX_REGION_RADIAL_CV = 0.35
MAX_CURVE_RADIAL_CV = 0.18
MIN_WIDE_ARC_BINS = 6
MIN_RECOVERED_ARC_CONTIGUOUS_BINS = 5
MIN_RECOVERED_ARC_AREA_PX = 12
MIN_RECOVERED_ARC_CONTRAST = 1.25
MIN_ARC_ALIGNMENT = 0.75
MIN_ARC_CONTIGUOUS_BINS = 4
MIN_ARC_SPAN_DEG = 30
MIN_ARC_CONTRAST = 1.15
MIN_RING_AREA_PX = 24
MIN_RING_RADIUS_FACTOR = 1.12
MIN_RING_COVERED_BINS = 20
MIN_RING_CONTIGUOUS_BINS = 14
MIN_RING_CONTRAST = 1.25
RING_COVERAGE_TARGET_FRACTION = 0.80
RING_CONTINUITY_TARGET_FRACTION = 0.75
RING_COVERAGE_WEIGHT = 0.35
RING_RADIAL_COHERENCE_WEIGHT = 0.30
RING_CONTRAST_WEIGHT = 0.20
RING_CONTINUITY_WEIGHT = 0.15

# Region ranking and score aggregation.
MIN_PAIR_SEPARATION_DEG = 25
PAIR_SEPARATION_RANGE_DEG = 100
PAIR_RADIUS_FLOOR_PX = 1.0
PAIR_RELATIVE_RADIUS_GAP_LIMIT = 0.4
MIN_ANCHOR_SCORE = 0.60
MIN_ANCHOR_CONTIGUOUS_DEG = 60
MAX_OTHER_RADIUS_FACTOR = 1.6
MAX_REPORTED_REGIONS = 6
REGION_POOL_SIZE = 2
BEST_REGION_MAX_POINTS = 80
SECOND_REGION_MAX_POINTS = 15
PAIR_AGREEMENT_MAX_POINTS = 5
DOMINANT_CURVE_MAX_POINTS = 95
MAX_CUTOUT_SCORE = 100.0


def unit(x):
    return float(np.clip(x, 0.0, 1.0))


def estimate_center(gray, x, y, scale):
    h, w = gray.shape
    prior = np.exp(-((x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2)
                   / (2 * (CENTER_PRIOR_SIGMA_FRACTION * scale) ** 2))
    smooth = cv2.GaussianBlur(
        gray, (0, 0), sigmaX=max(CENTER_MIN_SMOOTH_SIGMA_PX, CENTER_SMOOTH_SIGMA_FRACTION * scale),
    )
    py, px = np.unravel_index(np.argmax(smooth * prior), gray.shape)
    nearby = (x - px) ** 2 + (y - py) ** 2 < (CENTER_LOCAL_RADIUS_FRACTION * scale) ** 2
    weights = np.maximum(smooth - np.percentile(smooth[nearby], CENTER_BACKGROUND_PERCENTILE), 0.0) * nearby
    total = float(weights.sum())
    return (float((weights * x).sum() / total), float((weights * y).sum() / total)) if total else (float(px), float(py))


def border_lines(gray, scale):
    h, w = gray.shape
    edges = cv2.Canny((gray * 255).astype(np.uint8), *CANNY_THRESHOLDS)
    candidates = cv2.HoughLinesP(
        edges, HOUGH_DISTANCE_STEP_PX, HOUGH_ANGLE_STEP_RAD, max(HOUGH_MIN_VOTES, int(HOUGH_VOTE_FRACTION * scale)),
        minLineLength=int(MIN_LINE_LENGTH_FRACTION * scale),
        maxLineGap=max(HOUGH_MAX_GAP_FLOOR_PX, int(LINE_GAP_FRACTION * scale)),
    )
    if candidates is None:
        return []

    def near(x, y):
        return min(x, y, w - 1 - x, h - 1 - y) < LINE_BORDER_MARGIN_FRACTION * scale

    lines = []
    for x1, y1, x2, y2 in candidates.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        a, b = near(x1, y1), near(x2, y2)
        if not length or not ((a and b) or (length >= MIN_SINGLE_BORDER_LINE_FRACTION * scale and (a or b))):
            continue
        t = np.linspace(*LINE_SAMPLE_INTERVAL, num=max(MIN_LINE_SAMPLES, int(length)))
        x, y = x1 + t * dx, y1 + t * dy
        nx, ny = -dy / length, dx / length

        def sample(offset):
            xi = np.clip(np.rint(x + offset * nx).astype(int), 0, w - 1)
            yi = np.clip(np.rint(y + offset * ny).astype(int), 0, h - 1)
            return gray[yi, xi]

        ridge = np.maximum.reduce([sample(offset) for offset in LINE_RIDGE_OFFSETS_PX])
        contrast = ridge - 0.5 * (sample(-LINE_BACKGROUND_OFFSET_PX) + sample(LINE_BACKGROUND_OFFSET_PX))
        if (np.median(contrast) > MIN_LINE_MEDIAN_CONTRAST
                and np.mean(contrast > LINE_SAMPLE_CONTRAST_CUTOFF) > MIN_LINE_CONTRAST_FRACTION):
            lines.append(tuple(map(int, (x1, y1, x2, y2))))
    return sorted(lines, key=lambda a: math.hypot(a[2] - a[0], a[3] - a[1]), reverse=True)[:MAX_ARTIFACT_LINES]


def measure(x, y, residual, center, threshold, inner, outer):
    """Measure one connected region, returning its shape and score or None.

    x and y hold the region's pixel coordinates. center is the estimated
    object center, threshold is the residual cutoff, and inner and outer
    bound the allowed median distance from the center, in pixels.
    """
    h, w = residual.shape
    # Reject large regions or regions too close to the image edge.
    edge_distance = min(x.min(), y.min(), w - 1 - x.max(), h - 1 - y.max())
    if edge_distance <= REGION_BORDER_MARGIN_PX or len(x) > MAX_REGION_AREA_FRACTION * h * w:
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
    eig = np.maximum(eig, MIN_AXIS_VARIANCE)
    elongation = float(np.sqrt(eig.max() / eig.min()))
    radial = centroid - center
    centroid_radius = float(np.linalg.norm(radial))
    # Compare the major axis with the tangent at the centroid, ignoring sign.
    tangent = np.array([-radial[1], radial[0]]) / max(centroid_radius, RADIAL_NORMALIZATION_FLOOR)
    alignment = float(abs(np.dot(vectors[:, np.argmax(eig)], tangent)))

    # Measure radial scatter relative to the mean and residual flux relative to the cutoff.
    radii = np.linalg.norm(offsets, axis=1)
    cv = float(np.std(radii) / max(float(np.mean(radii)), RADIAL_NORMALIZATION_FLOOR))
    strength = float(np.mean(residual[y, x]) / max(threshold, RESIDUAL_RATIO_FLOOR))

    # Angular span excludes the largest gap between successive pixel angles.
    angles = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    ordered = np.sort(angles)
    span = float(np.degrees(2 * np.pi - np.diff(np.r_[ordered, ordered[0] + 2 * np.pi]).max()))
    # Count occupied angular bins and the longest run, allowing wraparound at zero.
    bins = (angles * ANGULAR_BIN_COUNT / (2 * np.pi)).astype(int) % ANGULAR_BIN_COUNT
    occupied = np.bincount(bins, minlength=ANGULAR_BIN_COUNT) > 0
    run = longest = 0
    for present in np.tile(occupied, 2):
        run = run + 1 if present else 0
        longest = max(run, longest)
    covered, contiguous = int(occupied.sum()), min(longest, ANGULAR_BIN_COUNT)

    # Scale the five arc features to [0, 1] before combining them with the arc weights.
    alignment_feature = unit((alignment - ALIGNMENT_FEATURE_BASELINE) / ALIGNMENT_FEATURE_RANGE)
    elongation_feature = unit((elongation - ELONGATION_FEATURE_BASELINE) / ELONGATION_FEATURE_RANGE)
    span_feature = unit((span - SPAN_FEATURE_BASELINE_DEG) / SPAN_FEATURE_RANGE_DEG)
    coherence = unit(1 - cv / RADIAL_CV_FEATURE_LIMIT)
    contrast = unit((strength - CONTRAST_FEATURE_BASELINE) / CONTRAST_FEATURE_RANGE)
    arc_score = sum((
        alignment_feature * ARC_TANGENTIAL_ALIGNMENT_WEIGHT,
        elongation_feature * ARC_ELONGATION_WEIGHT,
        span_feature * ARC_ANGULAR_SPAN_WEIGHT,
        coherence * ARC_RADIAL_COHERENCE_WEIGHT,
        contrast * ARC_RESIDUAL_CONTRAST_WEIGHT,
    ))
    # A curved region can have a centroid inside the inner radius even when its pixels lie farther out.
    accepted = (inner <= centroid_radius <= outer and alignment >= MIN_REGION_ALIGNMENT
                and elongation >= MIN_REGION_ELONGATION and span >= MIN_REGION_SPAN_DEG
                and cv <= MAX_REGION_RADIAL_CV)
    recovered = (centroid_radius < inner and covered >= MIN_WIDE_ARC_BINS
                 and contiguous >= MIN_RECOVERED_ARC_CONTIGUOUS_BINS and len(x) >= MIN_RECOVERED_ARC_AREA_PX
                 and cv <= MAX_CURVE_RADIAL_CV and strength >= MIN_RECOVERED_ARC_CONTRAST
                 and alignment >= MIN_ARC_ALIGNMENT and elongation >= MIN_REGION_ELONGATION)
    arc_allowed = recovered or (accepted and (covered < MIN_WIDE_ARC_BINS or cv <= MAX_CURVE_RADIAL_CV))
    # The arc-like label requires stronger geometric and contrast evidence.
    arc_like = (arc_allowed and contiguous >= MIN_ARC_CONTIGUOUS_BINS and span >= MIN_ARC_SPAN_DEG
                and alignment >= MIN_ARC_ALIGNMENT and cv <= MAX_CURVE_RADIAL_CV and strength >= MIN_ARC_CONTRAST)

    # Ring scoring uses angular coverage and continuity instead of axis alignment.
    ring_score = None
    if (len(x) >= MIN_RING_AREA_PX and radius >= MIN_RING_RADIUS_FACTOR * inner
            and covered >= MIN_RING_COVERED_BINS and contiguous >= MIN_RING_CONTIGUOUS_BINS
            and cv <= MAX_CURVE_RADIAL_CV and strength >= MIN_RING_CONTRAST):
        ring_score = sum((
            RING_COVERAGE_WEIGHT * unit(covered / (RING_COVERAGE_TARGET_FRACTION * ANGULAR_BIN_COUNT)),
            RING_RADIAL_COHERENCE_WEIGHT * coherence,
            RING_CONTRAST_WEIGHT * contrast,
            RING_CONTINUITY_WEIGHT * unit(contiguous / (RING_CONTINUITY_TARGET_FRACTION * ANGULAR_BIN_COUNT)),
        ))
    # Prefer the ring score if the arc label is ineligible or the ring scores higher.
    if ring_score is not None and (not arc_like or ring_score > arc_score):
        shape, score = "Ring-like", ring_score
    elif arc_allowed:
        shape, score = ("Arc-like" if arc_like else "Other"), arc_score
    else:
        return None
    return dict(shape=shape, centroid_x=float(centroid[0]), centroid_y=float(centroid[1]),
                radius_px=radius, angular_span_deg=span, angular_coverage_deg=ANGULAR_BIN_DEG * covered,
                contiguous_coverage_deg=ANGULAR_BIN_DEG * contiguous, tangential_alignment=alignment,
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
            gap = abs(ra - rb) / max(ra, rb, PAIR_RADIUS_FLOOR_PX)
            separation_score = unit((math.degrees(separation) - MIN_PAIR_SEPARATION_DEG) / PAIR_SEPARATION_RANGE_DEG)
            best = max(best, separation_score * unit(1 - gap / PAIR_RELATIVE_RADIUS_GAP_LIMIT))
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
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=REGION_CONNECTIVITY)
    regions = []
    min_area = max(MIN_REGION_AREA_PX, round(MIN_REGION_AREA_FRACTION * h * w))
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
                  and r["component_score"] >= MIN_ANCHOR_SCORE
                  and r["contiguous_coverage_deg"] >= MIN_ANCHOR_CONTIGUOUS_DEG), default=None)
    before = len(regions)
    if anchor is not None:
        regions = [r for r in regions
                   if r["shape"] in curve_types or r["radius_px"] <= MAX_OTHER_RADIUS_FACTOR * anchor]
    excluded = before - len(regions)
    regions.sort(key=lambda r: -r["component_score"])

    # Keep the stronger of the region pool and the dominant curve.
    geometry = pair_agreement(regions[:MAX_REPORTED_REGIONS], center)
    parts = [BEST_REGION_MAX_POINTS * regions[0]["component_score"] if regions else 0.0,
             SECOND_REGION_MAX_POINTS * regions[1]["component_score"] if len(regions) >= REGION_POOL_SIZE else 0.0,
             PAIR_AGREEMENT_MAX_POINTS * geometry]
    basis = "region_pool"
    curve = next((r for r in regions if r["shape"] in curve_types), None)
    if curve is not None and DOMINANT_CURVE_MAX_POINTS * curve["component_score"] > sum(parts):
        regions.remove(curve)
        regions.insert(0, curve)
        parts, basis = [DOMINANT_CURVE_MAX_POINTS * curve["component_score"], 0.0, 0.0], "single_curve"

    regions = regions[:MAX_REPORTED_REGIONS]
    retained_labels = tuple(region.pop("label") for region in regions)
    for position, region in enumerate(regions):
        region["region_contribution_points"] = parts[position] if position < REGION_POOL_SIZE else 0.0
    return retained_labels, dict(
        score=min(MAX_CUTOUT_SCORE, sum(parts)), score_basis=basis, pair_agreement=geometry,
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
        if scale < MIN_IMAGE_SIDE_PX:
            return ScoreResult.unscored("insufficient_resolution")

        # Normalize grayscale, estimate the center and threshold the positive residual.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        low, high = np.percentile(gray, GRAY_CLIP_PERCENTILES)
        if high - low < MIN_GRAY_CONTRAST:
            return ScoreResult.unscored("insufficient_contrast")
        gray = np.clip((gray - low) / (high - low), 0.0, 1.0)
        yy, xx = np.mgrid[:h, :w]
        center = estimate_center(gray, xx, yy, scale)
        inner, outer = INNER_RADIUS_FRACTION * scale, OUTER_RADIUS_FRACTION * scale
        distance = np.hypot(xx - center[0], yy - center[1])
        annulus = (inner <= distance) & (distance <= outer)
        smooth = cv2.GaussianBlur(
            gray, (0, 0), sigmaX=max(RESIDUAL_MIN_SMOOTH_SIGMA_PX, RESIDUAL_SMOOTH_SIGMA_FRACTION * scale),
        )
        residual = np.maximum(gray - smooth, 0.0)
        reference = residual[annulus]
        if not reference.size:
            return ScoreResult.unscored("empty_annulus")
        median = float(np.median(reference))
        noise = float(MAD_TO_SIGMA * np.median(np.abs(reference - median)))
        threshold = max(float(np.percentile(reference, RESIDUAL_CUTOFF_PERCENTILE)),
                        median + RESIDUAL_NOISE_MULTIPLIER * noise, MIN_RESIDUAL_CUTOFF)
        binary = ((residual > threshold) & annulus).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, CLOSING_KERNEL_SIZE)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Mask border-supported bright lines before grouping connected pixels.
        lines = border_lines(gray, scale)
        artifacts = np.zeros((h, w), dtype=np.uint8)
        stroke = max(MIN_ARTIFACT_WIDTH_PX, round(ARTIFACT_WIDTH_FRACTION * scale))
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
