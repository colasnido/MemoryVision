"""Measure an object's position relative to furniture in the same frame."""

from dataclasses import dataclass
from math import hypot, isfinite

from detector import Detection, FURNITURE_LABELS


Box = tuple[float, float, float, float]
MIN_FURNITURE_CONFIDENCE = 0.35
MIN_CONTAINMENT = 0.50
MAX_NORMALIZED_DISTANCE = 0.08
MIN_CONTAINMENT_GAP = 0.15
MIN_DISTANCE_GAP = 0.02


@dataclass
class FurnitureROI:
    label: str
    confidence: float
    box: Box
    box_inside: bool
    centroid_inside: bool
    containment: float
    distance_pixels: float
    normalized_distance: float


@dataclass
class SpatialResult:
    target_box: Box
    centroid: tuple[float, float]
    furniture: list[FurnitureROI]
    match: FurnitureROI | None
    explanation: str


def clip_box(box: Box, width: int, height: int) -> Box | None:
    if not all(isfinite(value) for value in box):
        return None
    left, top, right, bottom = box
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if left >= right or top >= bottom:
        return None
    return left, top, right, bottom


def furniture_box(detection: Detection, width: int, height: int) -> Box | None:
    if detection.label not in FURNITURE_LABELS:
        return None
    if not isfinite(detection.confidence) or detection.confidence < MIN_FURNITURE_CONFIDENCE:
        return None
    return clip_box(detection.box, width, height)


def choose_furniture(furniture: list[FurnitureROI]) -> tuple[FurnitureROI | None, str]:
    if not furniture:
        return None, "No usable furniture was detected in this frame."

    overlapping = [roi for roi in furniture if roi.containment >= MIN_CONTAINMENT]
    overlapping.sort(key=lambda roi: roi.containment, reverse=True)
    if overlapping:
        best = overlapping[0]
        if (
            len(overlapping) > 1
            and best.containment - overlapping[1].containment < MIN_CONTAINMENT_GAP
        ):
            return None, "Multiple furniture regions contain similar portions of the object."
        return best, f"The {best.label} region covers {best.containment:.1%} of the object box."

    nearby = [
        roi for roi in furniture
        if not roi.centroid_inside and roi.normalized_distance <= MAX_NORMALIZED_DISTANCE
    ]
    nearby.sort(key=lambda roi: roi.normalized_distance)
    if nearby:
        best = nearby[0]
        if (
            len(nearby) > 1
            and nearby[1].normalized_distance - best.normalized_distance < MIN_DISTANCE_GAP
        ):
            return None, "Multiple furniture regions are at similar distances."
        return best, f"The {best.label} is {best.normalized_distance:.1%} of the frame diagonal away."

    return None, "No furniture region met the overlap or distance threshold."


def localize_object(
    target: Detection, detections: list[Detection], width: int, height: int
) -> SpatialResult | None:
    target_box = clip_box(target.box, width, height)
    if target_box is None:
        return None

    x1, y1, x2, y2 = target_box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    object_area = (x2 - x1) * (y2 - y1)
    frame_diagonal = hypot(width, height)
    furniture = []
    for detection in detections:
        if detection is target:
            continue
        box = furniture_box(detection, width, height)
        if box is None:
            continue

        left, top, right, bottom = box
        overlap_width = max(0, min(x2, right) - max(x1, left))
        overlap_height = max(0, min(y2, bottom) - max(y1, top))
        containment = overlap_width * overlap_height / object_area
        box_inside = left <= x1 and top <= y1 and right >= x2 and bottom >= y2
        centroid_inside = left <= center_x <= right and top <= center_y <= bottom

        # Clamping the centroid to the rectangle gives its nearest point.
        nearest_x = min(max(center_x, left), right)
        nearest_y = min(max(center_y, top), bottom)
        distance = hypot(center_x - nearest_x, center_y - nearest_y)
        furniture.append(
            FurnitureROI(
                label=detection.label,
                confidence=detection.confidence,
                box=box,
                box_inside=box_inside,
                centroid_inside=centroid_inside,
                containment=containment,
                distance_pixels=distance,
                normalized_distance=distance / frame_diagonal,
            )
        )

    match, explanation = choose_furniture(furniture)
    return SpatialResult(target_box, (center_x, center_y), furniture, match, explanation)
