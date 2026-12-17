"""CIEN postprocessing: order every predicted polygon before exporting it."""

import copy
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from .algorithm import order_polygon


def fix_annotation(annotation):
    result = copy.deepcopy(annotation)
    polygons = result.get('segmentation')
    if not isinstance(polygons, list) or not polygons:
        raise ValueError(f"Annotation {result.get('id')} needs polygon segmentation, not RLE")
    if isinstance(polygons[0], (int, float)):
        polygons = [polygons]
    ordered, area = [], 0.0
    for polygon in polygons:
        values, polygon_area = order_polygon(polygon)
        ordered.append(values)
        area += polygon_area
    xs = [p[i] for p in ordered for i in range(0, len(p), 2)]
    ys = [p[i] for p in ordered for i in range(1, len(p), 2)]
    result.update(
        segmentation=ordered, area=area, bbox=[min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    )
    return result


class ContourOrderPool:
    """Bounded CPU process pipeline; preserve submission order and identities."""

    def __init__(self, workers=8, max_pending=None, on_complete=None):
        if workers < 1:
            raise ValueError('workers must be positive')
        self.workers = workers
        self.on_complete = on_complete
        self.max_pending = max_pending if max_pending is not None else 2 * workers
        if self.max_pending < 1:
            raise ValueError('max_pending must be positive')
        self.pending = deque()
        self.results = []
        self.pool = None
        self.finished = False
        self.peak_pending = 0

    def __enter__(self):
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context('spawn'))
        return self

    def _collect_one(self):
        self.results.append(self.pending.popleft().result())
        if self.on_complete is not None:
            self.on_complete()

    def submit(self, annotation):
        if self.finished:
            raise RuntimeError('Cannot submit after finish')
        if self.pool is None:
            self.results.append(fix_annotation(annotation))
            if self.on_complete is not None:
                self.on_complete()
        else:
            self.pending.append(self.pool.submit(fix_annotation, annotation))
            self.peak_pending = max(self.peak_pending, len(self.pending))
            if len(self.pending) >= self.max_pending:
                self._collect_one()

    def finish(self):
        while self.pending:
            self._collect_one()
        self.finished = True
        return self.results

    def __exit__(self, exc_type, exc, traceback):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=exc_type is not None)
        return False


def fix_document(document, workers=8):
    if (
        not isinstance(document, dict)
        or not isinstance(document.get('images'), list)
        or not isinstance(document.get('annotations'), list)
    ):
        raise ValueError('Expected COCO object containing images and annotations')
    with ContourOrderPool(workers) as ordering:
        for annotation in document['annotations']:
            ordering.submit(annotation)
        results = ordering.finish()
    return dict(document, annotations=results)


def write_ordered_document(ordered, destination):
    """Publish corrected COCO output atomically after every CPU task succeeds."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_text(json.dumps(ordered, ensure_ascii=False), encoding='utf-8')
    temporary.replace(destination)
    print(f'CIEN ordered contours: {destination} ({len(ordered["annotations"])} annotations)', flush=True)
    return destination


def save_ordered_contours(document, destination, workers=8):
    return write_ordered_document(fix_document(document, workers), destination)
