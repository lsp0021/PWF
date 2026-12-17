"""Batch sizes and data loading options shared by training and inference."""

CIEN_BATCH_SIZE = 16
MOBILENET_BATCH_SIZE = 16
APN_BATCH_SIZE = 1024
NUM_WORKERS = 8


def add_loader_options(parser):
    parser.add_argument(
        '--cien-batch-size',
        type=int,
        default=CIEN_BATCH_SIZE,
        help='CIEN images per batch (default: %(default)s)',
    )
    parser.add_argument(
        '--mobilenet-batch-size',
        type=int,
        default=MOBILENET_BATCH_SIZE,
        help='MobileNetV3-Large images per batch (default: %(default)s)',
    )
    parser.add_argument(
        '--apn-batch-size',
        type=int,
        default=APN_BATCH_SIZE,
        help='APN samples per batch (default: %(default)s)',
    )
    parser.add_argument(
        '--num-workers',
        '--workers',
        type=int,
        default=NUM_WORKERS,
        help='DataLoader workers per stage (default: %(default)s, 0 loads data in the main process)',
    )


def validate_loader_options(args):
    if min(args.cien_batch_size, args.mobilenet_batch_size, args.apn_batch_size) < 1:
        raise ValueError('All batch sizes must be positive')
    if args.num_workers < 0:
        raise ValueError('--num-workers must be nonnegative')
