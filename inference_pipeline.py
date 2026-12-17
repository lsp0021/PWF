"""Connect the three inference stages with shared provenance and run identity."""

import json

from inference_io import artifact, copy_artifact, stage_paths, write_record

STAGES = ('CIEN', 'single_image', 'time_series')


def execute(args, contours, plan):
    paths = {name: stage_paths(args.output / name) for name in STAGES}
    run_id = plan['run_id']
    pipeline = dict(plan, status='running', stages={name: {'status': 'pending'} for name in STAGES})
    pipeline_record = paths['time_series'].record / 'pipeline_run.json'
    for name in STAGES:
        write_record(
            paths[name].record / 'inference_run.json', {'run_id': run_id, 'stage': name, 'status': 'pending'}
        )
    write_record(pipeline_record, pipeline)
    active_stage = 'CIEN'
    try:
        cien = paths['CIEN']
        if args.start == 'images':
            from CIEN.infer import run as infer_cien

            ordered = infer_cien(
                args.images,
                args.cien_checkpoint,
                cien.root,
                args.device,
                metadata_csv=args.metadata_csv,
                run_id=run_id,
                num_workers=args.num_workers,
                prefetch_threads=args.cien_prefetch_threads,
                batch_size=args.cien_batch_size,
            )
            cien_record = json.loads((cien.record / 'inference_run.json').read_text(encoding='utf-8'))
        elif args.start == 'ordered':
            ordered = copy_artifact(contours, cien.result / 'ordered_contours.json')
            cien_record = {
                'run_id': run_id,
                'stage': 'CIEN',
                'status': 'complete',
                'start': 'ordered',
                'network_status': 'skipped',
                'order_fix_status': 'skipped',
                'input_contours': artifact(contours),
                'output_ordered_contours': artifact(ordered),
                'image_root': str(args.images),
                'metadata_csv': artifact(args.metadata_csv),
            }
            write_record(cien.record / 'inference_run.json', cien_record)
        else:
            raise ValueError('Only images and ordered entry points are supported')
        pipeline['stages']['CIEN'] = cien_record
        write_record(pipeline_record, pipeline)

        active_stage = 'single_image'
        from MobileNetV3_Large import infer as rgb

        predictions = rgb.run(
            ordered,
            args.images,
            args.rgb_checkpoint,
            paths['single_image'].root,
            args.device,
            batch_size=args.mobilenet_batch_size,
            num_workers=args.num_workers,
            metadata_csv=args.metadata_csv,
            run_id=run_id,
        )
        pipeline['stages']['single_image'] = json.loads(
            (paths['single_image'].record / 'inference_run.json').read_text(encoding='utf-8')
        )
        if pipeline['stages']['single_image']['input_contours'] != cien_record['output_ordered_contours']:
            raise ValueError('Single-image input does not match this run ordered contour artifact')
        write_record(pipeline_record, pipeline)

        active_stage = 'time_series'
        from APN.infer import run as forecast

        future = forecast(
            predictions,
            args.apn_checkpoint,
            paths['time_series'].root,
            args.device,
            args.horizons,
            args.history_end,
            args.metadata_csv,
            run_id,
            annotations=args.dataset_path / 'test_annotations.json',
            batch_size=args.apn_batch_size,
            num_workers=args.num_workers,
        )
        pipeline['stages']['time_series'] = json.loads(
            (paths['time_series'].record / 'inference_run.json').read_text(encoding='utf-8')
        )
        if (
            pipeline['stages']['time_series']['input_predictions']
            != pipeline['stages']['single_image']['output_predictions']
        ):
            raise ValueError('APN input does not match this run single-image predictions artifact')
        pipeline.update(status='complete', final_predictions=artifact(future))
        write_record(pipeline_record, pipeline)
    except Exception as error:
        failed = {
            'run_id': run_id,
            'stage': active_stage,
            'status': 'failed',
            'error': f'{type(error).__name__}: {error}',
        }
        pipeline['stages'][active_stage] = failed
        pipeline.update(status='failed', failed_stage=active_stage)
        write_record(paths[active_stage].record / 'inference_run.json', failed)
        write_record(pipeline_record, pipeline)
        raise
