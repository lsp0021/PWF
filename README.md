# Pig Weight Estimation and Growth Forecasting

CIEN extracts a pig's contour from an overhead RGB image. MobileNetV3-Large uses the image and contour to estimate body weight. APN uses up to seven days of weight estimates for the same pig to forecast its weight 1–28 days ahead.

Run the commands below from the project root. The default directories are `./dataset` for data and `./output` for results.

## Step 1. Install dependencies

Use Python 3.10 on Ubuntu. If your interpreter is called `python3`, use that command throughout this guide.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## Step 2. Build DCNv2 for CIEN

Build DCNv2 once on each machine that runs CIEN. On a CPU-only machine, skip the `nvcc` check.

```bash
nvcc --version
(cd CIEN/network/DCNv2_latest && python setup.py build_ext --inplace)
```

## Step 3. Train the models

Train one fold at a time (`--fold` 1–5). Training uses the first GPU (`cuda:0`) by default. Add `--device cpu` to train on the CPU.

Set `--dataset-path` to the directory containing `5fold/` and `--output-path` to the training output directory. The examples below read `./dataset/5fold/2/` and save checkpoints and logs under `./output/2/<model>/`, where `<model>` is `CIEN`, `MobileNetV3_Large`, or `APN`.

Training and testing use the same defaults. Each model has its own batch size.

| Model | Batch size | DataLoader workers |
| --- | --- | --- |
| CIEN | `--cien-batch-size 16` | `--num-workers 8` |
| MobileNetV3-Large | `--mobilenet-batch-size 16` | `--num-workers 8` |
| APN | `--apn-batch-size 1024` | `--num-workers 8` |

`--num-workers` applies to each selected stage. Set it to `0` to load data in the main process.

### Train all three stages

Use `--stage all` to train CIEN, MobileNetV3-Large, and APN in sequence on the selected fold.

```bash
python run_training.py --fold 2 --stage all --dataset-path ./dataset --output-path ./output \
  --cien-batch-size 16 --mobilenet-batch-size 16 --apn-batch-size 1024 --num-workers 8
```

### Train a single stage

Choose one of the following commands for the same fold. APN requires weight estimates from MobileNetV3-Large for that fold.

```bash
python run_training.py --fold 2 --stage CIEN --dataset-path ./dataset --output-path ./output \
  --cien-batch-size 16 --num-workers 8

python run_training.py --fold 2 --stage mobileNet --dataset-path ./dataset --output-path ./output \
  --mobilenet-batch-size 16 --num-workers 8

python run_training.py --fold 2 --stage APN --dataset-path ./dataset --output-path ./output \
  --apn-batch-size 1024 --num-workers 8
```

## Step 4. Test

Use the dataset and fold that match the checkpoints. Set `--checkpoint-root` to your training output directory or the `output` directory in the pretrained package. Both test modes require the test images, `test_annotations.json`, and `pig_data.csv`. Test results go to `--output-path` without copying the weights.

### Test the full pipeline

Start from the original images to evaluate contour extraction, single-image weight estimation, and forecasting together.

```bash
python run_inference.py --fold 2 --start images --device cuda:0 \
  --dataset-path ./dataset --checkpoint-root ./output --output-path ./output/inference_runs \
  --cien-batch-size 16 --mobilenet-batch-size 16 --apn-batch-size 1024 --num-workers 8
```

### Test with existing contours

Skip CIEN and test MobileNetV3-Large and APN using the ordered contours in `test_annotations.json`. Use `--contours` to supply a different COCO file.

```bash
python run_inference.py --fold 2 --start ordered --device cuda:0 \
  --dataset-path ./dataset --checkpoint-root ./output --output-path ./output/ordered_runs \
  --mobilenet-batch-size 16 --apn-batch-size 1024 --num-workers 8
```

Add `--check` to either command to verify the input paths without running the models. Each weight model writes `predictions.csv` and `metrics.json`. APN scores only forecast dates with measured weights.

## Step 5. Forecast weight in the web app

The pretrained package contains 15 checkpoints across five folds. For each model, the web app reads `<fold>/<model>/model/best.pth` under `--checkpoint-root`, for example `2/MobileNetV3_Large/model/best.pth`. Web jobs save their results separately under `--output-path`.

Start the local server on a CUDA GPU. The example uses the training output from Step 3. To use the pretrained package, set `--checkpoint-root` to its `output` directory, for example `./pretrained/output`.

```bash
python run_web.py --fold 2 --host 127.0.0.1 --port 8000 --device cuda:0 \
  --checkpoint-root ./output --output-path ./output/web_runs
```

1. Open [the local web app](http://127.0.0.1:8000) and select the last day of the seven-day observation window.
2. Upload one to seven images of the same pig, with at most one image per day. The app accepts PNG, JPEG, and WebP files up to 10 MB and 20 megapixels each.
3. Review the contours, daily weight estimates, and 28-day forecast. The forecast starts the day after the selected date. You can download it as a CSV file.

The app needs at least one valid contour. You can use it without a dataset or measured weights. Results are saved under `output/web_runs/<job_id>/`. Reopen a job at `/?job=<job_id>`.

The app processes one job at a time. The server listens on localhost by default and has no authentication.

### Third-party licenses

See the licenses for [MobileNetV3-Large](MobileNetV3_Large/LICENSE) and [DCNv2](CIEN/network/DCNv2_latest/LICENSE).
