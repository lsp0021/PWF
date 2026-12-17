"""Epoch checkpoints for all three training stages."""

import json
import random

import numpy as np
import torch

from common.artifacts import sha256
from training.data import resolve_predictions


def validate_resume(paths, args, run):
    """Check the original inputs before updating any run records."""
    previous = json.loads((paths.record / 'training_run.json').read_text(encoding='utf-8'))
    original = previous['arguments']
    if previous['status'] == 'complete' and args.epochs <= original['epochs']:
        raise ValueError(
            f'Training already finished. Increase --epochs beyond {original["epochs"]} to continue.'
        )
    for name in ('stage', 'fold', 'batch_size', 'train_samples_per_epoch', 'lr', 'weight_decay', 'seed'):
        if original[name] != getattr(args, name):
            raise ValueError(f'Cannot resume with a different {name}. Original value: {original[name]}')
    for name, source in run['inputs'].items():
        if source['sha256'] != previous['inputs'][name]['sha256']:
            raise ValueError(f'Training input changed since checkpoint: {name}')
    if args.stage == 'APN':
        if original['model_preset'] != args.model_preset:
            raise ValueError('Use the original --model-preset to resume APN')
        audit = json.loads((paths.record / 'data_audit.json').read_text(encoding='utf-8'))
        for split, source in audit['visual_exports'].items():
            path = resolve_predictions(args.prediction_root, split)
            if sha256(path) != source['sha256']:
                raise ValueError(f'MobileNet predictions changed for {split}. Start a new APN run.')
    run['initialized_from'] = previous.get('initialized_from') or original['init_checkpoint']


class TrainingCheckpoint:
    """Keep the most recent optimizer state separate from the selected inference weights."""

    def __init__(
        self,
        args,
        paths,
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        device,
        metadata,
        data_rng=None,
    ):
        self.args = args
        self.last_path = paths.model / 'last.pth'
        self.best_path = paths.model / 'best.pth'
        self.pending_best = self.best_path.with_suffix('.tmp')
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.generators = (train_loader.generator, val_loader.generator)
        self.device = device
        self.metadata = metadata
        self.data_rng = data_rng
        self.epoch = self.step = 0
        self.best, self.best_epoch = float('inf'), None
        if args.resume:
            self._restore()

    def _random_state(self):
        return dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
            loaders=[g.get_state() for g in self.generators],
            augmentation=self.data_rng.get_state() if self.data_rng is not None else None,
        )

    def _restore(self):
        state = torch.load(self.last_path, map_location='cpu', weights_only=False)
        if state['stage'] != self.args.stage or state['fold'] != self.args.fold:
            raise ValueError('Checkpoint stage or fold does not match the selected training run')
        self.epoch, self.step = state['epoch'], state['step']
        if self.epoch > self.args.epochs:
            raise ValueError(f'--epochs must be at least the completed epoch ({self.epoch})')
        self.best, self.best_epoch = state['best'], state['best_epoch']
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        if self.epoch == self.best_epoch and (self.pending_best.exists() or not self.best_path.is_file()):
            # A process may have stopped between publishing last.pth and best.pth.
            self._prepare_best(state['validation'])
            self.pending_best.replace(self.best_path)
        elif not self.best_path.is_file():
            raise FileNotFoundError(self.best_path)
        rng = state['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if self.device.type == 'cuda' and rng['cuda'] is not None:
            torch.cuda.set_rng_state(rng['cuda'], self.device)
        for generator, saved in zip(self.generators, rng['loaders']):
            generator.set_state(saved)
        if self.data_rng is not None:
            self.data_rng.set_state(rng['augmentation'])

    def _prepare_best(self, validation):
        data = dict(self.metadata, epoch=self.epoch, fold=self.args.fold)
        if self.args.stage == 'CIEN':
            data['validation_loss'] = validation
        else:
            data.update(validation=validation, optimizer_state=self.optimizer.state_dict())
        key = 'model_state' if self.args.stage == 'APN' else 'net'
        data[key] = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(data, self.pending_best)

    def finish_epoch(self, progress, train_loss, validation):
        self.epoch, self.step = progress.epoch, progress.step
        contour = self.args.stage == 'CIEN'
        score = validation if contour else validation['MAE']
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation score')
        if score < self.best:
            self.best, self.best_epoch = score, self.epoch
        if self.args.stage == 'APN':
            self.scheduler.step(self.epoch, score)
        else:
            self.scheduler.step()
        state = dict(
            stage=self.args.stage,
            fold=self.args.fold,
            epoch=self.epoch,
            step=self.step,
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            rng=self._random_state(),
            best=self.best,
            best_epoch=self.best_epoch,
            validation=validation,
        )
        temporary = self.last_path.with_suffix('.tmp')
        torch.save(state, temporary)
        if self.best_epoch == self.epoch:
            self._prepare_best(validation)
        progress.finish_epoch(
            train_loss=train_loss,
            best_epoch=self.best_epoch,
            next_lr=self.optimizer.param_groups[0]['lr'],
            stop_reason=getattr(self.scheduler, 'stop_reason', None),
            **{'validation_loss' if contour else 'validation': validation},
        )
        temporary.replace(self.last_path)
        if self.best_epoch == self.epoch:
            self.pending_best.replace(self.best_path)
