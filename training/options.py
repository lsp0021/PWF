"""Training defaults shared by the command planner and individual model runners."""

import math
from dataclasses import dataclass

from APN.training_schedule import MAX_EPOCHS
from common.loader_options import add_loader_options


@dataclass(frozen=True)
class Hyperparameters:
    epochs: int
    lr: float
    weight_decay: float


DEFAULTS = {
    'CIEN': Hyperparameters(300, 1e-4, 5e-4),
    'mobileNet': Hyperparameters(200, 1e-3, 1e-4),
    'APN': Hyperparameters(MAX_EPOCHS, 1e-3, 1e-4),
}
CIEN_MILESTONES = (50, 100, 150, 200, 250)


def add_training_options(parser):
    add_loader_options(parser)
    parser.add_argument(
        '--device', default='cuda:0', help='Training device: cuda:0 (default), cuda:N, cpu or auto'
    )
    parser.add_argument('--threads', type=int, default=4, help='PyTorch CPU threads (default: %(default)s)')
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume one stage from its model/last.pth. --epochs is the target total.',
    )
    parser.add_argument(
        '--epochs', type=int, help='Override all selected stages (CIEN 300, MobileNet/APN 200)'
    )
    parser.add_argument('--lr', type=float, help='Initial learning rate (CIEN 1e-4, MobileNet/APN 1e-3)')
    parser.add_argument('--weight-decay', type=float, help='Weight decay (CIEN 5e-4, MobileNet/APN 1e-4)')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=20,
        help='Report every N training and validation batches, plus the first and last (default 20)',
    )


def resolve_hyperparameters(args, stage):
    defaults = DEFAULTS[stage]
    epochs = defaults.epochs if args.epochs is None else args.epochs
    lr = defaults.lr if args.lr is None else args.lr
    decay = defaults.weight_decay if args.weight_decay is None else args.weight_decay
    if epochs < 1 or args.log_interval < 1:
        raise ValueError('--epochs and --log-interval must be positive')
    if stage == 'APN' and epochs > MAX_EPOCHS:
        raise ValueError(f'The APN training schedule supports at most {MAX_EPOCHS} epochs')
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(decay) or decay < 0:
        raise ValueError('Learning rate must be positive and weight decay must be nonnegative')
    return Hyperparameters(epochs, lr, decay)
