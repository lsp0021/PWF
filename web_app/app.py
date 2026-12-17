"""Handle image uploads, queue forecast jobs and serve prediction results."""

import io
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from common.paths import ROOT

from .config import Settings, atomic_json, read_json


def normalize_image(content, destination, settings):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                if image.format not in {'PNG', 'JPEG', 'WEBP'}:
                    raise ValueError('Choose a JPG, PNG or WebP image.')
                if image.width * image.height > settings.max_image_pixels:
                    raise ValueError('Choose an image with no more than 20 megapixels.')
                image.load()
                ImageOps.exif_transpose(image).convert('RGB').save(destination, format='PNG')
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ValueError('The image is unreadable or too large. Choose another image.') from error


def launch_worker(job, settings):
    with (job / 'job.log').open('w', encoding='utf-8') as log:
        command = [sys.executable, '-u', '-m', 'web_app.worker', '--job-dir', str(job)]
        with subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == 'posix'
        ) as process:
            try:
                code = process.wait(timeout=settings.timeout_seconds)
            except subprocess.TimeoutExpired:
                # On Ubuntu, terminate the whole GPU/CPU child process tree, not only the API worker.
                if os.name == 'posix':
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                raise
            if code:
                raise subprocess.CalledProcessError(code, command)


def create_app(settings=None, runner=None):
    settings = settings or Settings()
    settings.storage.mkdir(parents=True, exist_ok=True)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='weight-inference')
    capacity = threading.BoundedSemaphore(settings.max_pending_jobs)
    runner = runner or launch_worker

    # A server restart cannot resume interrupted GPU processes automatically.
    for path in settings.storage.glob('*/status.json'):
        status = read_json(path)
        if status.get('status') in {'queued', 'running'}:
            status.update(
                status='failed',
                stage='failed',
                progress=0,
                message='The server restarted. Please submit your images again.',
            )
            atomic_json(path, status)

    @asynccontextmanager
    async def lifespan(app):
        yield
        executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(
        title='Pig Weight Forecast', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.settings = settings

    def job_folder(job_id):
        if not re.fullmatch(r'[0-9a-f]{32}', job_id):
            raise HTTPException(404, 'Forecast not found.')
        folder = settings.storage / job_id
        if not (folder / 'status.json').is_file():
            raise HTTPException(404, 'This forecast is no longer available.')
        return folder

    def execute(job):
        try:
            runner(job, settings)
            status = read_json(job / 'status.json')
            if status.get('status') not in {'complete', 'failed'}:
                raise RuntimeError('worker did not finish')
        except Exception as error:
            status = read_json(job / 'status.json')
            if status.get('status') != 'failed':
                message = (
                    'The forecast timed out. Please try again later.'
                    if isinstance(error, subprocess.TimeoutExpired)
                    else 'The forecast failed. Check the server log and model setup.'
                )
                atomic_json(
                    job / 'status.json',
                    dict(id=job.name, status='failed', stage='failed', progress=0, message=message),
                )
        finally:
            capacity.release()

    @app.get('/api/health')
    def health():
        return dict(
            status='ok',
            fold=settings.fold,
            window_days=7,
            horizon_days=28,
            models_present=all(path.is_file() for path in settings.checkpoints.values()),
            max_file_mb=settings.max_file_bytes // (1024 * 1024),
        )

    @app.post('/api/jobs', status_code=202)
    async def submit(request: Request):
        length = request.headers.get('content-length')
        if length:
            try:
                oversized = int(length) > 7 * settings.max_file_bytes + 1024 * 1024
            except ValueError:
                raise HTTPException(400, 'Invalid upload size.')
            if oversized:
                raise HTTPException(413, 'Upload too large. Each image can be up to 10 MB.')
        async with request.form(max_files=7, max_fields=10, max_part_size=settings.max_file_bytes) as form:
            if set(form) - {'window_end', 'pig_id', *(f'day_{i}' for i in range(7))}:
                raise HTTPException(422, 'The request contains unsupported fields.')
            for key in form:
                if len(form.getlist(key)) != 1:
                    raise HTTPException(422, 'Upload only one image per day.')
            end = form.get('window_end', '')
            if not isinstance(end, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', end):
                raise HTTPException(422, 'Select a valid end date for the observation window.')
            try:
                cutoff = date.fromisoformat(end)
                start = cutoff - timedelta(days=6)
            except (ValueError, OverflowError):
                raise HTTPException(422, 'The observation dates are invalid.')
            pig = form.get('pig_id', '') or 'Unnamed pig'
            if not isinstance(pig, str) or len(pig) > 64 or any(ord(char) < 32 for char in pig):
                raise HTTPException(
                    422, 'The pig ID can contain up to 64 characters and must exclude control characters.'
                )
            uploads = {i: form.get(f'day_{i}') for i in range(7)}
            if any(value is not None and not isinstance(value, UploadFile) for value in uploads.values()):
                raise HTTPException(422, 'Each upload must be an image file.')
            uploads = {
                i: upload
                for i, upload in uploads.items()
                if isinstance(upload, UploadFile) and upload.filename
            }
            if not uploads:
                raise HTTPException(422, 'Upload at least one image to run a forecast.')
            if not capacity.acquire(blocking=False):
                raise HTTPException(429, 'The forecast queue is full. Please try again later.')
            job = settings.storage / uuid4().hex
            job.mkdir()
            (job / 'input').mkdir()
            days = []
            try:
                for i in range(7):
                    upload = uploads.get(i)
                    row = dict(
                        index=i,
                        date=(start + timedelta(days=i)).isoformat(),
                        uploaded=upload is not None,
                        weight_kg=None,
                        overlay_url=None,
                        original_url=None,
                    )
                    if upload:
                        content = await upload.read(settings.max_file_bytes + 1)
                        if len(content) > settings.max_file_bytes:
                            raise HTTPException(413, f'The image for day {i + 1} exceeds 10 MB.')
                        try:
                            await run_in_threadpool(
                                normalize_image, content, job / 'input' / f'day_{i}.png', settings
                            )
                        except ValueError as error:
                            raise HTTPException(422, f'Day {i + 1} — {error}')
                        row.update(
                            original_name=Path(upload.filename.replace('\\', '/')).name[:160],
                            original_url=f'/api/jobs/{job.name}/files/original_day_{i}.png',
                        )
                    days.append(row)
                atomic_json(job / 'request.json', dict(pig_id=pig, window_end=end, days=days))
                atomic_json(job / 'config.json', settings.serializable())
                atomic_json(
                    job / 'status.json',
                    dict(id=job.name, status='queued', stage='queued', progress=0, message='Forecast queued'),
                )
                executor.submit(execute, job)
            except Exception:
                capacity.release()
                # Only this newly created upload directory is removed on validation failure.
                assert job.resolve().parent == settings.storage
                shutil.rmtree(job)
                raise
        return dict(id=job.name, status='queued')

    @app.get('/api/jobs/{job_id}')
    def status(job_id: str):
        job = job_folder(job_id)
        state = read_json(job / 'status.json')
        result = job / 'result.json'
        state['result'] = read_json(result) if result.exists() else None
        return state

    @app.get('/api/jobs/{job_id}/files/{filename}')
    def files(job_id: str, filename: str):
        job = job_folder(job_id)
        match = re.fullmatch(r'(original|overlay)_day_([0-6])\.png', filename)
        if match:
            folder = 'input' if match[1] == 'original' else 'overlays'
            path = job / folder / f'day_{match[2]}.png'
            if path.is_file():
                return FileResponse(
                    path, media_type='image/png', headers={'Cache-Control': 'private, max-age=3600'}
                )
        elif filename in {'forecast.csv', 'result.json'}:
            path = job / filename
            if path.is_file():
                return FileResponse(path, filename=filename)
        raise HTTPException(404, 'File not found.')

    app.mount('/', StaticFiles(directory=Path(__file__).parent / 'static', html=True), name='web')
    return app
