"""Train and evaluate a single CIEN, MobileNetV3-Large or APN model."""

import argparse
from pathlib import Path
from uuid import uuid4

import torch

from common.artifacts import artifact, write_record
from common.loader_options import validate_loader_options
from common.paths import DEFAULT_FOLD, FOLDS
from training.checkpoint import TrainingCheckpoint, validate_resume
from training.common import fit_regression, load_initial, loader, setup
from training.data import SPLITS, CIENDataset, RGBDataset, resolve_predictions, split_records
from training.options import (
    CIEN_MILESTONES,
    add_training_options,
    resolve_hyperparameters,
)
from training.progress import training_log


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['CIEN', 'mobileNet', 'APN'], required=True)
    p.add_argument('--dataset_path', type=Path, required=True)
    p.add_argument('--fold', type=int, choices=FOLDS, default=DEFAULT_FOLD)
    p.add_argument('--image-root', type=Path)
    p.add_argument('--output_path', type=Path, required=True)
    p.add_argument('--prediction-root', type=Path)
    add_training_options(p)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init-checkpoint', type=Path)
    p.add_argument('--model-preset', choices=['default', 'small'], default='default')
    p.add_argument('--train-samples-per-epoch', type=int, default=0)
    p.add_argument('--audit-only', action='store_true')
    return p


def export_rgb(model, datasets, args, device, paths):
    import csv

    run_id = uuid4().hex
    model.eval()
    for split, dataset in datasets.items():
        destination = paths.result / split / 'predictions.csv'
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('w', encoding='utf-8-sig', newline='') as stream:
            fields = [
                'run_id',
                'pig_id',
                'date',
                'true_weight_kg',
                'image_id',
                'annotation_id',
                'file_name',
                'predicted_weight_kg',
                'absolute_error_kg',
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            with torch.inference_mode():
                for inputs, _, indices in loader(dataset, args, device):
                    values = model(inputs.to(device)).reshape(-1).cpu().tolist()
                    for index, value in zip(indices.tolist(), values):
                        if not torch.isfinite(torch.tensor(value)) or value <= 0:
                            raise ValueError(
                                'MobileNet produced nonpositive/nonfinite weights; APN history export aborted'
                            )
                        raw = dataset.samples[index]
                        writer.writerow(
                            dict(
                                run_id=run_id,
                                pig_id=raw['pig_id'],
                                date=raw['date'],
                                true_weight_kg=raw['true_weight_kg'],
                                image_id=raw['image']['id'],
                                annotation_id=raw['annotations'][0]['id'],
                                file_name=raw['file_name'],
                                predicted_weight_kg=value,
                                absolute_error_kg=abs(value - raw['true_weight_kg']),
                            )
                        )
        print(f'MobileNet {split} export: {destination}', flush=True)
    write_record(
        paths.result / 'visual_provenance.json',
        dict(
            run_id=run_id,
            model=artifact(paths.model / 'best.pth'),
            history_source='MobileNet predictions only',
            masks='ground-truth ordered contours',
            training_history_provenance='in_sample',
            validation_test_provenance='held_out pigs; selected checkpoint chosen on val only',
            predictions={s: artifact(paths.result / s / 'predictions.csv') for s in SPLITS},
        ),
    )


def train_rgb(args, device, paths, records):
    datasets = {s: RGBDataset(args.dataset_path, s, records, args.image_root) for s in SPLITS}
    from MobileNetV3_Large.model import CSNet

    model = CSNet().to(device)
    load_initial(model, args.init_checkpoint, 'net', device)
    config = dict(model_id='MobileNetV3-Large', input_mode='rgb', input_h=288, input_w=480)
    fit_regression(model, datasets, args, device, paths, dict(model_config=config))
    export_rgb(model, datasets, args, device, paths)


def train_apn(args, device, paths):
    from APN.infer import build_dataset
    from APN.infer import run as evaluate_apn
    from APN.model import MODEL_PROFILES, FutureWeightAPN

    datasets, audit, exports = {}, {}, {}
    for split in SPLITS:
        source = resolve_predictions(args.prediction_root, split)
        datasets[split], _, _, _ = build_dataset(
            source, args.dataset_path / 'pig_data.csv', args.dataset_path / f'{split}_annotations.json'
        )
        audit[split] = datasets[split].coverage()
        exports[split] = artifact(source)
    write_record(
        paths.record / 'data_audit.json',
        dict(history_view='P', target_view='G', splits=audit, visual_exports=exports),
    )
    if args.audit_only:
        return
    config = dict(
        model=MODEL_PROFILES[args.model_preset],
        model_profile=args.model_preset,
        model_type='apn',
        history_days=7,
        training_view='P',
        target_source='G',
        protocol='Rolling calendar with a 7-day history',
        visual_exports=exports,
        data_root=str(args.dataset_path),
        history_input='MobileNet predicted_weight_kg only',
    )
    model = FutureWeightAPN(**config['model']).to(device)
    load_initial(model, args.init_checkpoint, 'model_state', device)
    fit_regression(model, datasets, args, device, paths, dict(config=config), apn=True)
    # Use the same test export format as the inference pipeline.
    evaluate_apn(
        resolve_predictions(args.prediction_root, 'test'),
        paths.model / 'best.pth',
        paths.root,
        str(device),
        metadata_csv=args.dataset_path / 'pig_data.csv',
        annotations=args.dataset_path / 'test_annotations.json',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compact=True,
    )


def move_batch(batch, device):
    return {key: value if key == 'meta' else value.to(device) for key, value in batch.items()}


def train_cien(args, device, paths):
    from CIEN.configs.default_CIEN import config as cfg
    from CIEN.dataset.collate_batch import collate_batch
    from CIEN.network import Network
    from CIEN.train.trainer import NetworkWrapper

    datasets = {s: CIENDataset(args.dataset_path, s, cfg, args.image_root) for s in SPLITS}
    net = Network(cfg).to(device)
    load_initial(net, args.init_checkpoint, 'net', device)
    wrapper = NetworkWrapper(net, weight_dict=cfg.train.weight_dict).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, CIEN_MILESTONES, gamma=0.5)
    train_loader = loader(datasets['train'], args, device, training=True, collate_fn=collate_batch)
    val_loader = loader(datasets['val'], args, device, collate_fn=collate_batch)

    def validation(data_loader, epoch, progress=None):
        wrapper.eval()
        total, count = 0.0, 0
        batches = progress.batches(data_loader, 'val') if progress else data_loader
        with torch.no_grad():
            for batch in batches:
                batch = move_batch(batch, device)
                batch['epoch'] = epoch
                _, loss, stats = wrapper(batch)
                n = len(batch['inp'])
                total += float(loss) * n
                count += n
                if progress and progress.due:
                    progress.report(count, avg_loss=total / count, **stats)
        return total / count

    checkpoint = TrainingCheckpoint(
        args,
        paths,
        net,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        device,
        dict(selection='minimum validation supervised focal+OT loss'),
        data_rng=cfg.data.data_rng,
    )
    with training_log(paths.record, args, device, checkpoint) as progress:
        for epoch in range(checkpoint.epoch + 1, args.epochs + 1):
            progress.start_epoch(epoch, optimizer.param_groups[0]['lr'])
            wrapper.train()
            total, count = 0.0, 0
            for batch in progress.batches(train_loader, 'train'):
                batch = move_batch(batch, device)
                batch['epoch'] = epoch
                optimizer.zero_grad(set_to_none=True)
                _, loss, stats = wrapper(batch)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite CIEN training loss')
                loss.backward()
                torch.nn.utils.clip_grad_value_(net.parameters(), 40.0)
                optimizer.step()
                n = len(batch['inp'])
                total += float(loss.detach()) * n
                count += n
                progress.report(count, **stats)
            val = validation(val_loader, epoch, progress)
            checkpoint.finish_epoch(progress, total / count, val)
    load_initial(net, paths.model / 'best.pth', 'net', device)
    write_record(
        paths.result / 'training_metrics.json',
        dict(
            fold=args.fold,
            best_epoch=checkpoint.best_epoch,
            validation_loss=checkpoint.best,
            test_supervised_loss=validation(
                loader(datasets['test'], args, device, collate_fn=collate_batch), checkpoint.best_epoch
            ),
            metric='supervised focal + OT loss; not COCO AP',
        ),
    )


def main():
    args = parser().parse_args()
    validate_loader_options(args)
    args.batch_size = getattr(args, f'{args.stage.lower()}_batch_size')
    params = resolve_hyperparameters(args, args.stage)
    args.epochs, args.lr, args.weight_decay = params.epochs, params.lr, params.weight_decay
    args.dataset_path = args.dataset_path.expanduser().resolve()
    if args.stage == 'mobileNet' and not args.audit_only:
        records, _, audit = split_records(args.dataset_path)
    else:
        records = None
        audit = split_records(args.dataset_path)[2]
    device, paths = setup(args)
    record_path = paths.record / 'training_run.json'
    input_names = ('pig_data.csv', *(f'{split}_annotations.json' for split in SPLITS))
    run = dict(
        stage=args.stage,
        fold=args.fold,
        arguments=vars(args),
        split_audit=audit,
        selection='validation only; test after training',
        inputs={name: artifact(args.dataset_path / name) for name in input_names},
    )
    if args.resume:
        validate_resume(paths, args, run)
    write_record(record_path, dict(run, status='audit' if args.audit_only else 'running'))
    try:
        if args.audit_only and args.stage != 'APN':
            write_record(record_path, dict(run, status='audit_complete'))
            return
        if args.stage == 'CIEN':
            train_cien(args, device, paths)
        elif args.stage == 'mobileNet':
            train_rgb(args, device, paths, records)
        else:
            train_apn(args, device, paths)
    except Exception as error:
        write_record(record_path, dict(run, status='failed', error=str(error)))
        raise
    write_record(record_path, dict(run, status='audit_complete' if args.audit_only else 'complete'))


if __name__ == '__main__':
    main()
