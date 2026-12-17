"""Join contour image names to authoritative CSV identities and weight labels."""

import csv
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

from fold_paths import dataset_for_fold

DEFAULT_CSV = dataset_for_fold(None, None)[0] / 'pig_data.csv'


def normalized_name(value):
    name = str(value).strip().replace('\\', '/')
    while name.startswith('./'):
        name = name[2:]
    parts = name.split('/')
    if len(parts) > 1 and parts[0].lower() in {'image', 'images', 'test', 'train', 'val'}:
        parts = parts[1:]
    return '/'.join(parts)


def resolve_image_path(image_root, filename):
    """Find exactly one matching image within the supplied image root."""
    root = Path(image_root).resolve()
    name = str(filename).strip().replace('\\', '/')
    while name.startswith('./'):
        name = name[2:]
    names = {name, normalized_name(name)}
    candidates = set()
    for relative in names:
        for prefix in ('', 'test', 'images', 'image', 'images/test', 'image/test'):
            path = (root / prefix / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'Image path escapes image root: {filename}')
            if path.is_file():
                candidates.add(path)
    if len(candidates) != 1:
        raise ValueError(f'Expected one image under {root} for {filename!r}; found {len(candidates)}')
    return next(iter(candidates))


class Metadata:
    def __init__(self, path=DEFAULT_CSV):
        self.by_name = {}
        self.by_basename = defaultdict(set)
        self.by_day = defaultdict(list)
        self.age_by_day = {}
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            required = {'id', 'date', 'file path', 'weight(kg)'}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f'Metadata CSV needs columns {sorted(required)}: {path}')
            for row_number, row in enumerate(reader, 2):
                name = normalized_name(row['file path'])
                pig_id = row['id'].strip()
                if not name or not pig_id:
                    raise ValueError(f'Blank image name or pig ID at CSV row {row_number}')
                day = datetime.strptime(row['date'].strip().replace('-', '/'), '%Y/%m/%d').date().isoformat()
                if row.get('ages', '').strip():
                    age = float(row['ages'])
                    if not math.isfinite(age) or age < 0 or not age.is_integer():
                        raise ValueError(f'Invalid age at CSV row {row_number}')
                    key = pig_id, day
                    if key in self.age_by_day and self.age_by_day[key] != int(age):
                        raise ValueError(f'Conflicting daily ages for {pig_id} on {day}')
                    self.age_by_day[key] = int(age)
                value = row['weight(kg)'].strip()
                weight = None if value.lower() in {'', '-', 'nan', 'none', 'null'} else float(value)
                if weight is not None and (not math.isfinite(weight) or weight < 0):
                    raise ValueError(f'Invalid true weight at CSV row {row_number}')
                record = {'pig_id': pig_id, 'date': day, 'true_weight_kg': weight}
                if name in self.by_name and self.by_name[name] != record:
                    raise ValueError(f'Conflicting CSV records for {name}')
                if name not in self.by_name and weight is not None:
                    self.by_day[pig_id, day].append(weight)
                self.by_name[name] = record
                self.by_basename[PurePosixPath(name).name].add(name)

    def for_image(self, filename):
        name = normalized_name(filename)
        if name in self.by_name:
            return self.by_name[name].copy()
        candidates = self.by_basename.get(PurePosixPath(name).name, set())
        if len(candidates) != 1:
            raise ValueError(f'Expected one CSV match for {filename!r}, found {len(candidates)}')
        return self.by_name[next(iter(candidates))].copy()

    def true_weight(self, pig_id, day):
        values = self.by_day.get((pig_id, day), [])
        if not values:
            return None
        if max(values) - min(values) > 1e-6:
            raise ValueError(f'Conflicting CSV daily true weights for {pig_id} on {day}')
        return values[0]
