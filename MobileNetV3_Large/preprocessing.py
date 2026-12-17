"""Foreground preparation for MobileNetV3-Large RGB training and inference."""

import cv2
import numpy as np


def validate_polygon(component):
    try:
        polygon = np.asarray(component, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None, 'invalid_polygon_coordinates'
    if len(polygon) < 3 or len(np.unique(polygon, axis=0)) < 3:
        return None, 'too_few_distinct_polygon_vertices'
    if not np.isfinite(polygon).all():
        return None, 'nonfinite_polygon_coordinates'
    following = np.roll(polygon, -1, axis=0)
    area = abs(float(np.sum(polygon[:, 0] * following[:, 1] - following[:, 0] * polygon[:, 1]) / 2))
    if area < 5.0:
        return None, 'polygon_area_below_5_pixels'
    return polygon, None


def polygon_mask(polygons, height, width):
    """Union polygon components in the COCO image coordinate system."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        # Clip before conversion to avoid integer overflow for malformed input.
        safe = np.clip(np.rint(polygon), -1000000, 1000000).astype(np.int32)
        cv2.fillPoly(mask, [safe], color=1)
    return mask


def read_image(path):
    """Decode Windows Unicode filenames without cv2.imread's path limitation."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error, ValueError):
        return None


def prepare_image(bgr, mask, input_h=288, input_w=480):
    """Normalize RGB values to [0, 1] and letterbox the masked image with zero padding."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or mask.shape != bgr.shape[:2]:
        raise ValueError('Image must be BGR HxWx3 and mask must match its HxW')
    mask = (mask > 0).astype(np.uint8)
    foreground = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    foreground *= mask[:, :, None]
    height, width = bgr.shape[:2]
    scale = min(input_h / height, input_w / width)
    resized_h = max(1, min(input_h, round(height * scale)))
    resized_w = max(1, min(input_w, round(width * scale)))
    if (resized_h, resized_w) != (height, width):
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        foreground = cv2.resize(foreground, (resized_w, resized_h), interpolation=interpolation)
        mask = cv2.resize(mask, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
    foreground *= mask[:, :, None]
    canvas = np.zeros((input_h, input_w, 3), dtype=np.float32)
    top, left = (input_h - resized_h) // 2, (input_w - resized_w) // 2
    canvas[top : top + resized_h, left : left + resized_w] = foreground
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))
