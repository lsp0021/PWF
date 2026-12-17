"""Validation-driven five-stage training budget shared by all training tasks."""

import math

MAX_EPOCHS = 200
STAGE_EPOCHS = 40
PLATEAU_EPOCHS = 20
MAX_REDUCTIONS = 4
LR_GAMMA = 0.5


def schedule_config(max_epochs=MAX_EPOCHS):
    return {
        'type': 'StageOrPlateau',
        'max_epochs': max_epochs,
        'stage_epochs': STAGE_EPOCHS,
        'plateau_epochs': PLATEAU_EPOCHS,
        'max_reductions': MAX_REDUCTIONS,
        'gamma': LR_GAMMA,
        'after_fourth_reduction': 'stop on 20 plateau epochs or hard epoch budget',
        'monitor': 'strict improvement of global best validation MAE',
        'reset_stage_and_plateau_on_reduction': True,
        'final_evaluation_checkpoint': 'best.pth',
    }


class TrainingSchedule:
    """Call after validation; changed LR applies to the following epoch.

    Each stage lasts at most 40 epochs. Twenty epochs without a new global
    best end the stage early. After four reductions, only a 20-epoch plateau
    or the hard run budget stops training. The hard run budget wins
    on its last epoch, so a finished run never performs a useless reduction.
    """

    def __init__(self, optimizer, max_epochs=MAX_EPOCHS):
        if not 1 <= max_epochs <= MAX_EPOCHS:
            raise ValueError('Epoch budget must be within 1..200')
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.best_mae = math.inf
        self.best_epoch = 0
        self.last_epoch = 0
        self.stage_epochs = 0
        self.bad_epochs = 0
        self.reductions = 0
        self.improved = False
        self.lr_reduced = False
        self.reduction_reason = None
        self.stop_reason = None

    def step(self, epoch, validation_mae):
        if self.stop_reason is not None:
            raise RuntimeError('Training schedule already stopped')
        if epoch != self.last_epoch + 1:
            raise ValueError('Training epochs must be consecutive, starting at 1')
        value = float(validation_mae)
        if not math.isfinite(value) or value < 0:
            raise ValueError('Validation MAE must be finite and nonnegative')
        self.last_epoch = epoch
        self.stage_epochs += 1
        self.improved = value < self.best_mae
        self.lr_reduced = False
        self.reduction_reason = None
        if self.improved:
            self.best_mae, self.best_epoch = (value, epoch)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if epoch == self.max_epochs:
            self.stop_reason = 'max_epochs'
        else:
            self._prepare_next_epoch()
        return self.stop_reason is not None

    def _prepare_next_epoch(self):
        if self.bad_epochs >= PLATEAU_EPOCHS:
            reason = 'plateau'
        elif self.reductions < MAX_REDUCTIONS and self.stage_epochs >= STAGE_EPOCHS:
            reason = 'stage_limit'
        else:
            return
        if self.reductions == MAX_REDUCTIONS:
            self.stop_reason = 'lr_budget_exhausted_' + reason
            return
        for group in self.optimizer.param_groups:
            group['lr'] *= LR_GAMMA
        self.reductions += 1
        self.lr_reduced = True
        self.reduction_reason = reason
        self.stage_epochs = self.bad_epochs = 0

    def load_state_dict(self, state):
        if state['policy'] != schedule_config(state['policy']['max_epochs']):
            raise ValueError('APN checkpoint uses a different learning rate policy')
        for name in self.state_dict():
            if name != 'policy':
                setattr(self, name, state[name])
        if self.last_epoch < self.max_epochs and self.stop_reason == 'max_epochs':
            # The former final epoch skipped the transition to the next learning rate.
            self.stop_reason = None
            self._prepare_next_epoch()

    def state_dict(self):
        return {
            'policy': schedule_config(self.max_epochs),
            **{
                name: getattr(self, name)
                for name in (
                    'best_mae',
                    'best_epoch',
                    'last_epoch',
                    'stage_epochs',
                    'bad_epochs',
                    'reductions',
                    'improved',
                    'lr_reduced',
                    'reduction_reason',
                    'stop_reason',
                )
            },
        }
