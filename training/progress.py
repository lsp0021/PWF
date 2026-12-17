"""Batch progress, remaining time estimates and per-epoch training records."""

import json
from contextlib import contextmanager
from time import perf_counter

import torch
from tqdm import tqdm


def duration(seconds):
    minutes, seconds = divmod(round(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def format_metrics(metrics, precision):
    return ' '.join(
        f'{key}={float(value):.{precision}f}' if value is not None else f'{key}=N/A'
        for key, value in metrics.items()
    )


@contextmanager
def training_log(record, args, device, checkpoint):
    history_path = record / 'history.jsonl'
    previous = []
    if args.resume:
        # A crash can leave a partial row after the last committed checkpoint.
        with history_path.open('r+', encoding='utf-8') as stream:
            for epoch in range(1, checkpoint.epoch + 1):
                row = json.loads(stream.readline())
                if row['epoch'] != epoch:
                    raise ValueError(f'Incomplete epoch history in {history_path}')
                previous.append(row)
            stream.truncate(stream.tell())
    mode = 'a' if args.resume else 'w'
    with (
        (record / 'training.log').open(mode, encoding='utf-8') as log,
        history_path.open(mode, encoding='utf-8') as history,
    ):
        progress = TrainingProgress(args, device, log, history)
        if args.resume:
            progress.completed_seconds = previous[-1]['elapsed_seconds']
            progress.completed_validation_seconds = sum(row['validation_seconds'] for row in previous)
            progress.step = checkpoint.step
            if args.stage == 'CIEN':
                progress.recorder.step = checkpoint.step
                progress.recorder.total_batch_time = sum(row['train_seconds'] for row in previous)
            progress.write(f'[{args.stage}] resumed from epoch {checkpoint.epoch}, step {checkpoint.step}')
        yield progress


class TrainingProgress:
    def __init__(self, args, device, log, history):
        self.stage = args.stage
        self.epochs = args.epochs
        self.interval = args.log_interval
        self.device = device
        self.log = log
        self.history = history
        self.completed_seconds = 0.0
        self.completed_validation_seconds = 0.0
        self.step = 0
        if self.stage == 'CIEN':
            from CIEN.train.recorder import Recorder

            self.recorder = Recorder()
        self.write(
            f'[{self.stage}] epochs={args.epochs} batch_size={args.batch_size} num_workers={args.num_workers} '
            f'device={device} '
            f'lr={args.lr:g} weight_decay={args.weight_decay:g} log_interval={self.interval}'
        )

    def write(self, message, *, log_extra='', console=True):
        if console:
            print(message, flush=True)
        print(message + log_extra, file=self.log, flush=True)

    def start_epoch(self, epoch, lr):
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        self.epoch = epoch
        self.lr = lr
        self.phase_seconds = {}
        self.started = perf_counter()

    def batches(self, loader, phase):
        """Measure loader wait separately and include worker startup in phase time."""
        self.phase = phase
        self.total = len(loader)
        self.data_seconds = 0.0
        if self.stage == 'CIEN' and phase == 'val':
            loader = tqdm(
                loader,
                desc='val',
                dynamic_ncols=True,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
            )
        self.phase_start = previous = perf_counter()
        for self.batch, batch in enumerate(loader, 1):
            self.batch_start = previous
            self.data_time = perf_counter() - previous
            self.data_seconds += self.data_time
            if phase == 'train':
                self.step += 1
            self.due = self.batch in (1, self.total) or self.batch % self.interval == 0
            yield batch
            previous = perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.phase_seconds[phase] = perf_counter() - self.phase_start

    def report(self, samples, **metrics):
        contour_training = self.stage == 'CIEN' and self.phase == 'train'
        if contour_training:
            self.recorder.update(metrics, self.data_time, perf_counter() - self.batch_start)
        if not self.due:
            return
        elapsed = max(perf_counter() - self.phase_start, 1e-9)
        batch_time = elapsed / self.batch
        remaining = batch_time * (self.total - self.batch)
        # Include validation and checkpoint time once a complete epoch has been observed.
        if self.epoch > 1:
            epoch_estimate = self.completed_seconds / (self.epoch - 1)
            validation = self.completed_validation_seconds / (self.epoch - 1)
        else:
            epoch_estimate = self.phase_seconds.get('train', 0.0) + elapsed + remaining
            validation = 0.0
        stage_eta = remaining + (self.epochs - self.epoch) * epoch_estimate
        if self.phase == 'train':
            stage_eta += validation
        memory = (
            f'{torch.cuda.max_memory_allocated(self.device) / 2**20:.0f}MiB'
            if self.device.type == 'cuda'
            else 'N/A'
        )
        if contour_training:
            self.write(
                self.recorder.format(self.epoch, self.total - self.batch, self.lr),
                log_extra=(
                    f'  iter: {self.batch}/{self.total}  stage_eta: {duration(stage_eta)}'
                    f'  data_time: {self.recorder.data_time:.4f}s'
                    f'  batch_time: {self.recorder.batch_time:.4f}s'
                    f'  speed: {samples / elapsed:.2f} samples/s  max_mem: {memory}'
                ),
            )
            return
        values = format_metrics(metrics, 5)
        self.write(
            f'[{self.stage} {self.phase}] epoch={self.epoch}/{self.epochs} '
            f'batch={self.batch}/{self.total} ({self.batch / self.total:.1%}) step={self.step} '
            f'eta={duration(remaining)} stage_eta={duration(stage_eta)} '
            f'elapsed={duration(elapsed)} lr={self.lr:.6g} {values}',
            log_extra=(
                f' data_time={self.data_seconds / self.batch:.4f}s batch_time={batch_time:.4f}s'
                f' speed={samples / elapsed:.2f} samples/s max_mem={memory}'
            ),
            console=self.stage != 'CIEN',
        )

    def finish_epoch(self, *, train_loss, best_epoch, next_lr, stop_reason=None, **results):
        seconds = perf_counter() - self.started
        train = self.phase_seconds['train']
        validation = self.phase_seconds['val']
        self.completed_seconds += seconds
        self.completed_validation_seconds += validation
        eta = 0.0 if stop_reason else self.completed_seconds / self.epoch * (self.epochs - self.epoch)
        row = dict(
            epoch=self.epoch,
            train_loss=train_loss,
            best_epoch=best_epoch,
            lr=self.lr,
            next_lr=next_lr,
            train_seconds=train,
            validation_seconds=validation,
            epoch_seconds=seconds,
            seconds=seconds,
            elapsed_seconds=self.completed_seconds,
            eta_seconds=eta,
            **results,
        )
        if stop_reason:
            row['stop_reason'] = stop_reason
        print(json.dumps(row), file=self.history, flush=True)
        if 'validation_loss' in results:
            self.write(
                f'epoch: {self.epoch}/{self.epochs}  train_loss: {train_loss:.4f}  '
                f'val_loss: {results["validation_loss"]:.4f}  best_epoch: {best_epoch}  '
                f'epoch_time: {seconds:.3f}s',
                log_extra=(
                    f'  train: {train:.3f}s  val: {validation:.3f}s  '
                    f'elapsed: {duration(self.completed_seconds)}  stage_eta: {duration(eta)}'
                    f'  lr: {self.lr:.6f}  next_lr: {next_lr:.6f}'
                ),
            )
            return
        score = format_metrics({key: results['validation'][key] for key in ('MAE', 'MAPE', 'RMSE')}, 6)
        self.write(
            f'[{self.stage}] epoch={self.epoch}/{self.epochs} train_loss={train_loss:.6f} {score} '
            f'best_epoch={best_epoch} lr={self.lr:.6g} epoch_time={seconds:.3f}s'
            + (f' stop={stop_reason}' if stop_reason else ''),
            log_extra=(
                f' train={train:.3f}s val={validation:.3f}s elapsed={duration(self.completed_seconds)}'
                f' stage_eta={duration(eta)} next_lr={next_lr:.6g}'
            ),
        )
