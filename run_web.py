"""Serve the weight forecasting interface and API on one port."""

import argparse
from pathlib import Path

from common.paths import DEFAULT_FOLD, FOLDS, add_checkpoint_root_argument


def main():
    from web_app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--storage',
        '--output-path',
        '--output_path',
        type=Path,
        default=Settings.storage,
        help='Upload and prediction storage (default: OUTPUT_PATH or ./output/web_runs)',
    )
    parser.add_argument('--fold', type=int, choices=FOLDS, default=DEFAULT_FOLD)
    add_checkpoint_root_argument(parser)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be 1..65535')
    if not args.device.startswith('cuda'):
        parser.error('The image application requires CIEN on CUDA')
    settings = Settings(
        storage=args.storage, device=args.device, fold=args.fold, checkpoint_root=args.checkpoint_root
    )
    try:
        settings.require_checkpoints()
    except FileNotFoundError as error:
        parser.error(str(error))
    import uvicorn

    from web_app.app import create_app

    # One HTTP process with one sequential GPU queue.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
