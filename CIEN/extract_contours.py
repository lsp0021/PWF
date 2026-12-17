"""Extract and order CIEN contours in a dedicated GPU process."""

import argparse
import importlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, groupby, islice
from pathlib import Path

from common.loader_options import CIEN_BATCH_SIZE, NUM_WORKERS

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


parser = argparse.ArgumentParser(description=__doc__)

parser.add_argument('--config_file', default='default_CIEN')
parser.add_argument('--checkpoint', type=Path, required=True, help='CIEN checkpoint for the selected fold')
parser.add_argument(
    '--image_dir', required=True, help='directory containing images only (no annotation json needed)'
)
parser.add_argument('--output_dir', required=True, help='directory to save corrected ordered_contours.json')
parser.add_argument('--timing-output', type=Path, help='Write extraction throughput as JSON')
parser.add_argument(
    '--with_nms',
    default=False,
    type=lambda x: x.lower() == 'true',
    help='if True, will use nms post-process operation',
)
parser.add_argument(
    '--stage',
    default='final',
    help='which stage of the contour will be generated',
    choices=['init', 'coarse', 'final'],
)
parser.add_argument('--device', default=0, type=int, help='device idx')
parser.add_argument(
    '--num-workers', '--num_workers', default=NUM_WORKERS, type=int, help='DataLoader workers'
)
parser.add_argument('--prefetch-threads', default=0, type=int, help='Threads to read and preprocess images')
parser.add_argument(
    '--cien-batch-size', default=CIEN_BATCH_SIZE, type=int, help='Image batch size for the CIEN backbone'
)


class InferenceDataset:
    def __init__(self, image_dir, cfg):
        self.image_dir = Path(image_dir)
        self.cfg = cfg
        if not self.image_dir.exists():
            raise FileNotFoundError('image directory not found: {}'.format(self.image_dir))

        self.image_paths = sorted(
            p for p in self.image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        if len(self.image_paths) == 0:
            raise RuntimeError('no images found in: {}'.format(self.image_dir))

    def __getitem__(self, index):
        import cv2

        from .dataset.utils import augment

        img_path = self.image_paths[index]
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError('failed to read image: {}'.format(img_path))

        ori_h, ori_w = img.shape[:2]
        _, inp, _, _, _, center, scale, _ = augment(
            img,
            'test',
            self.cfg.data.data_rng,
            self.cfg.data.eig_val,
            self.cfg.data.eig_vec,
            self.cfg.data.mean,
            self.cfg.data.std,
            self.cfg.commen.down_ratio,
            self.cfg.data.input_h,
            self.cfg.data.input_w,
            self.cfg.data.scale_range,
            self.cfg.data.scale,
            self.cfg.test.test_rescale,
            self.cfg.data.test_scale,
        )

        ret = {'inp': inp}
        rel_name = img_path.relative_to(self.image_dir).as_posix()
        meta = {
            'center': center,
            'img_id': index + 1,
            'scale': scale,
            'img_name': rel_name,
            'ori_h': ori_h,
            'ori_w': ori_w,
            'test': '',
        }
        ret.update({'meta': meta})
        return ret

    def __len__(self):
        return len(self.image_paths)


def get_cfg(args):
    cfg = importlib.import_module('.configs.' + args.config_file, __package__).config
    cfg.test.with_nms = bool(args.with_nms)
    cfg.test.test_stage = args.stage
    return cfg


def prefetch_images(dataset, indices, workers, pending_limit=16):
    indices = iter(indices)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque(
            executor.submit(dataset.__getitem__, index) for index in islice(indices, pending_limit)
        )
        for index in indices:
            pending.append(executor.submit(dataset.__getitem__, index))
            yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def collate_images(images):
    """Keep native resolutions and file order when a batch contains different image sizes."""
    from .dataset.collate_batch import collate_batch

    return [collate_batch(list(group)) for _, group in groupby(images, key=lambda item: item['inp'].shape)]


def predict_batch(network, inp, batch):
    if len(inp) == 1:
        return [network(inp, batch)]
    outputs, features = network.backbone(inp)
    predictions = []
    # The contour decoder operates on one image. Batch only the backbone.
    for index in range(len(inp)):
        prediction = {name: tensor[index : index + 1] for name, tensor in outputs.items()}
        network.train_decoder(
            batch,
            features[index : index + 1],
            prediction,
            is_training=False,
            ignore=network.test_stage == 'init',
        )
        predictions.append(prediction)
    return predictions


def run_infer(cfg, args):
    from time import perf_counter

    import torch
    from torch.utils.data import DataLoader

    from common.artifacts import write_record
    from inference.reporting import progress, summary

    from . import nms
    from .contour_order_fix.infer import ContourOrderPool, write_ordered_document
    from .dataset.utils import affine_transform, get_affine_transform
    from .network import Network
    from .train.utils import load_network

    started = perf_counter()
    network = Network(cfg).cuda()
    load_network(network, args.checkpoint)
    network.eval()

    image_dir = Path(args.image_dir).expanduser().resolve()
    dataset = InferenceDataset(image_dir, cfg)
    batch_size = args.cien_batch_size
    if args.prefetch_threads:
        images = prefetch_images(
            dataset, range(len(dataset)), args.prefetch_threads, pending_limit=max(16, 2 * batch_size)
        )
        batches = chain.from_iterable(
            collate_images(list(islice(images, batch_size))) for _ in range(0, len(dataset), batch_size)
        )
    else:
        batches = chain.from_iterable(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_images,
            )
        )

    stage = {'init': 'poly_init', 'coarse': 'poly_coarse', 'final': 'poly_final'}
    stage_key = stage[cfg.test.test_stage]

    result_dir = Path(args.output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    coco_images = []
    coco_categories = [{'id': 1, 'name': 'pig', 'supercategory': 'animal'}]
    ann_id = 1
    extraction_seconds = 0.0

    with (
        progress(len(dataset), 'CIEN GPU', 'image') as image_progress,
        progress(0, 'CIEN CPU ordering', 'contour', position=1) as contour_progress,
        ContourOrderPool(on_complete=lambda: contour_progress.update(1)) as ordering,
    ):
        while True:
            batch_started = perf_counter()
            batch = next(batches, None)
            if batch is None:
                break
            with torch.no_grad():
                outputs = predict_batch(network, batch['inp'].cuda(), batch)
            meta = batch['meta']
            h, w = batch['inp'].size(2), batch['inp'].size(3)
            raw_annotations = []
            for index, output in enumerate(outputs):
                if cfg.test.with_nms:
                    nms.post_process(output, cfg)
                detection = output['detection'].detach().cpu().numpy()
                polygons = output[stage_key].detach().cpu().numpy()
                img_id = int(meta['img_id'][index])
                coco_images.append(
                    {
                        'id': img_id,
                        'file_name': meta['img_name'][index],
                        'height': int(meta['ori_h'][index]),
                        'width': int(meta['ori_w'][index]),
                    }
                )
                if not len(polygons):
                    continue
                transform = get_affine_transform(
                    meta['center'][index].numpy(), meta['scale'][index].numpy(), 0, [w, h], inv=1
                )
                for detection_row, polygon in zip(detection, polygons):
                    flat = affine_transform(polygon, transform).reshape(-1).tolist()
                    raw_annotations.append(
                        {
                            'id': ann_id,
                            'image_id': img_id,
                            'category_id': int(detection_row[3]) + 1,
                            'segmentation': [flat],
                            'iscrowd': 0,
                            'score': round(float(detection_row[2]), 4),
                        }
                    )
                    ann_id += 1
            torch.cuda.synchronize()
            extraction_seconds += perf_counter() - batch_started
            for annotation in raw_annotations:
                contour_progress.total += 1
                ordering.submit(annotation)
            image_progress.update(len(outputs))

        coco_annotations = ordering.finish()

    coco_dict = {'images': coco_images, 'annotations': coco_annotations, 'categories': coco_categories}

    destination = write_ordered_document(coco_dict, result_dir / 'ordered_contours.json')
    overall_seconds = perf_counter() - started
    if args.timing_output:
        write_record(
            args.timing_output,
            {
                'count': len(dataset),
                'seconds': extraction_seconds,
                'unit': 'image/s',
                'per_second': len(dataset) / extraction_seconds,
                'with_ordering_seconds': overall_seconds,
                'with_ordering_per_second': len(dataset) / overall_seconds,
                'scope': 'image reading, preprocessing, synchronized CIEN inference and raw contour decoding; '
                'excludes worker submission/wait, contour reordering and output writing',
            },
        )
    summary('CIEN extraction', len(dataset), extraction_seconds, 'image')
    summary(
        'CIEN',
        len(dataset),
        overall_seconds,
        'image',
        corrected_contours=len(coco_annotations),
    )
    return destination


if __name__ == '__main__':
    args = parser.parse_args()
    if args.cien_batch_size < 1 or args.prefetch_threads < 0 or args.num_workers < 0:
        parser.error('Batch size must be positive and image readers must be nonnegative')
    if args.prefetch_threads and args.num_workers:
        parser.error('Choose either image loading threads or DataLoader worker processes')
    import torch

    cfg = get_cfg(args)
    torch.cuda.set_device(args.device)
    run_infer(cfg, args)
