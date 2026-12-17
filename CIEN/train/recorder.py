"""Rolling loss and timing statistics for contour training."""

from collections import defaultdict, deque
from datetime import timedelta
from statistics import fmean


class Recorder:
    def __init__(self, window_size=20):
        self.windows = defaultdict(lambda: deque(maxlen=window_size))
        self.data_times = deque(maxlen=window_size)
        self.batch_times = deque(maxlen=window_size)
        self.total_batch_time = 0.0
        self.step = 0

    def update(self, losses, data_time, batch_time):
        self.step += 1
        self.total_batch_time += batch_time
        for name, value in losses.items():
            self.windows[name].append(value.detach().item())
        self.data_times.append(data_time)
        self.batch_times.append(batch_time)

    @property
    def data_time(self):
        return fmean(self.data_times)

    @property
    def batch_time(self):
        return fmean(self.batch_times)

    def format(self, epoch, remaining_batches, lr):
        eta = timedelta(seconds=int(self.total_batch_time / self.step * remaining_batches))
        fields = [f'eta: {eta}', f'epoch: {epoch}', f'step: {self.step}']
        fields.extend(f'{key}: {fmean(values):.4f}' for key, values in self.windows.items())
        fields.append(f'lr: {lr:.6f}')
        return '  '.join(fields)
