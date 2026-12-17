"""Authoritative split identities and RGB/CIEN training datasets."""

import json
from collections import defaultdict
from pathlib import Path

from inference_metadata import Metadata, normalized_name, resolve_image_path

SPLITS = ('train', 'val', 'test')


def resolve_predictions(root, split):
    if root is None:
        raise ValueError('APN requires --prediction-root from trained MobileNet exports')
    for name in ('predictions.csv', 'result.csv', 'results.csv'):
        path = Path(root) / split / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'APN needs {root}/{split}/predictions.csv. Train MobileNet first or set --prediction-root.'
    )


def split_records(root):
    root = Path(root)
    metadata = Metadata(root / 'pig_data.csv')
    records, documents, audit = {}, {}, {}
    for split in SPLITS:
        path = root / f'{split}_annotations.json'
        doc = json.loads(path.read_text(encoding='utf-8-sig'))
        if not doc.get('images') or not isinstance(doc.get('annotations'), list):
            raise ValueError(f'Nonempty COCO images/annotations required: {path}')
        samples, names, pigs, days = [], set(), set(), set()
        by_image = defaultdict(list)
        for ann in doc['annotations']:
            by_image[ann['image_id']].append(ann)
        for image in doc['images']:
            name = normalized_name(image['file_name'])
            if name in names:
                raise ValueError(f'Duplicate image in {split}: {name}')
            identity = metadata.for_image(name)
            names.add(name)
            pigs.add(identity['pig_id'])
            days.add((identity['pig_id'], identity['date']))
            samples.append(dict(identity, file_name=name, image=image, annotations=by_image[image['id']]))
        records[split], documents[split] = samples, doc
        audit[split] = dict(images=len(samples), pigs=len(pigs), pig_days=len(days))
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            for field in ('file_name', 'pig_id'):
                overlap = {r[field] for r in records[left]} & {r[field] for r in records[right]}
                if overlap:
                    raise ValueError(f'{field} overlap between {left}/{right}: {sorted(overlap)[:5]}')
    return records, documents, audit


def split_image_root(dataset, split, image_root=None):
    if image_root is None:
        directory = Path(dataset) / split
    else:
        root = Path(image_root).expanduser().resolve()
        directory = next(
            (
                candidate
                for candidate in (root / split, root / 'images' / split, root / 'image' / split)
                if candidate.is_dir()
            ),
            root,
        )
    if not directory.is_dir():
        raise FileNotFoundError(f'Image directory for {split} is missing: {directory}; set --image-root')
    return directory


class RGBDataset:
    def __init__(self, root, split, records, image_root=None):
        self.samples = records[split]
        self.root = split_image_root(root, split, image_root)
        for row in self.samples:
            if row['true_weight_kg'] is None or row['true_weight_kg'] <= 0:
                raise ValueError(f'Positive true weight required: {row["file_name"]}')
            if len(row['annotations']) != 1:
                raise ValueError(f'One ground-truth pig polygon per RGB image required: {row["file_name"]}')
            row['path'] = resolve_image_path(self.root, row['file_name'])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch
        from MobileNetV3_Large.preprocessing import (
            polygon_mask,
            prepare_image,
            read_image,
            validate_polygon,
        )

        row = self.samples[index]
        bgr = read_image(row['path'])
        if bgr is None:
            raise ValueError(f'Cannot decode image: {row["path"]}')
        components = row['annotations'][0]['segmentation']
        if not isinstance(components, list) or not components:
            raise ValueError('RGB training requires COCO polygon segmentation')
        if isinstance(components[0], (float, int)):
            components = [components]
        polygons = []
        for component in components:
            polygon, reason = validate_polygon(component)
            if reason:
                raise ValueError(f'Invalid ground-truth polygon: {row["file_name"]}: {reason}')
            polygons.append(polygon)
        mask = polygon_mask(polygons, bgr.shape[0], bgr.shape[1])
        if not mask.any():
            raise ValueError(f'Empty ground-truth mask: {row["file_name"]}')
        return (
            torch.from_numpy(prepare_image(bgr, mask)),
            torch.tensor(row['true_weight_kg'], dtype=torch.float32),
            index,
        )


class CIENDataset:
    """Load CIEN annotations for one split and resolve its image paths."""

    def __init__(self, root, split, cfg, image_root=None):
        from CIEN.dataset.TrainDataset import Dataset

        images = split_image_root(root, split, image_root)
        self.inner = Dataset(str(Path(root) / f'{split}_annotations.json'), str(images), split, cfg)
        for image in self.inner.coco.imgs.values():
            image['file_name'] = str(resolve_image_path(images, image['file_name']))

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        return self.inner[index]
