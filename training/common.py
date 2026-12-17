"""Training, checkpoint selection and reproducible loaders."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from common.artifacts import stage_paths, write_record
from inference.reporting import weight_errors
from training.checkpoint import TrainingCheckpoint
from training.progress import training_log


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def setup(args):
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.num_workers < 0
        or args.lr <= 0
        or args.weight_decay < 0
        or args.threads < 1
        or args.train_samples_per_epoch < 0
    ):
        raise ValueError('Invalid training hyperparameters')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(
        'cuda:0'
        if args.device == 'auto' and torch.cuda.is_available()
        else ('cpu' if args.device == 'auto' else args.device)
    )
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use --device cpu to train on the CPU.')
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.seed)
    output = Path(args.output_path).resolve()
    if args.resume:
        if args.init_checkpoint or args.audit_only:
            raise ValueError('--resume cannot be combined with initialization or an audit')
        if not (output / 'model/last.pth').is_file():
            raise FileNotFoundError(output / 'model/last.pth')
    elif output.exists() and any(p.is_file() for p in output.rglob('*')):
        raise FileExistsError(
            f'Choose an empty stage output directory; existing models are preserved: {output}'
        )
    return device, stage_paths(output, create_model=True)


def loader(dataset, args, device, training=False, collate_fn=None):
    if not len(dataset):
        raise ValueError('Training/validation/test dataset has no usable samples')
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if training and args.train_samples_per_epoch:
        sampler = RandomSampler(
            dataset,
            replacement=False,
            num_samples=min(args.train_samples_per_epoch, len(dataset)),
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        worker_init_fn=seed_worker,
        generator=generator,
        collate_fn=collate_fn,
    )


def load_initial(model, path, key, device):
    if path:
        data = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(data[key], strict=True)


def evaluate_regression(model, data_loader, device, progress=None):
    model.eval()
    y, p = [], []
    batches = progress.batches(data_loader, 'val') if progress else data_loader
    with torch.inference_mode():
        for inputs, target, _ in batches:
            value = model(inputs.to(device)).reshape(-1).cpu().numpy()
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite model prediction')
            y.extend(target.numpy().tolist())
            p.extend(value.tolist())
            if progress and progress.due:
                progress.report(len(y), **weight_errors(value, target.numpy()))
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    denominator = ((y - y.mean()) ** 2).sum()
    return dict(
        n_samples=len(y),
        **weight_errors(p, y),
        R2=float(1 - (e**2).sum() / denominator) if denominator else None,
    )


def fit_regression(model, datasets, args, device, paths, checkpoint_data, apn=False):
    from APN.training_schedule import TrainingSchedule

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        TrainingSchedule(optimizer, max_epochs=args.epochs)
        if apn
        else torch.optim.lr_scheduler.MultiStepLR(optimizer, [50, 100, 150], gamma=0.5)
    )
    criterion = torch.nn.SmoothL1Loss()
    train_loader = loader(datasets['train'], args, device, training=True)
    val_loader = loader(datasets['val'], args, device)
    checkpoint = TrainingCheckpoint(
        args, paths, model, optimizer, scheduler, train_loader, val_loader, device, checkpoint_data
    )
    with training_log(paths.record, args, device, checkpoint) as progress:
        for epoch in range(checkpoint.epoch + 1, args.epochs + 1):
            if apn and scheduler.stop_reason:
                break
            progress.start_epoch(epoch, optimizer.param_groups[0]['lr'])
            model.train()
            total, count = 0.0, 0
            for inputs, targets, _ in progress.batches(train_loader, 'train'):
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(inputs).reshape(-1)
                loss = criterion(prediction, targets)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                batch_loss = loss.item()
                total += batch_loss * len(targets)
                count += len(targets)
                if progress.due:
                    progress.report(
                        count,
                        loss=batch_loss,
                        avg_loss=total / count,
                        **weight_errors(prediction.detach().cpu().numpy(), targets.cpu().numpy()),
                    )
            validation = evaluate_regression(model, val_loader, device, progress)
            checkpoint.finish_epoch(progress, total / count, validation)
    data = torch.load(paths.model / 'best.pth', map_location=device, weights_only=False)
    model.load_state_dict(data['model_state' if apn else 'net'])
    report = dict(
        best_epoch=checkpoint.best_epoch,
        selection='minimum validation MAE; test evaluated after selection',
        splits={
            split: evaluate_regression(model, loader(ds, args, device), device)
            for split, ds in datasets.items()
        },
    )
    write_record(paths.result / 'training_metrics.json', report)
    return report
