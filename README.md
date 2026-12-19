# Marine oil-spill detection

This project uses a single-channel ResNet-18 U-Net to segment potential oil slicks in SAR images. FastAPI serves the model. A browser demo shows the largest contour and illustrates how drift backtracking and AIS vessel ranking could use the detection.

## Architecture

```mermaid
flowchart LR
  A[PNG / JPEG / TIFF] --> B[Validate and decode grayscale]
  B --> C[Normalize overlapping tiles]
  C --> D[U-Net probabilities]
  D --> E[Average overlaps and threshold]
  E --> F[Largest contour]
  F --> G[Backtrack drift]
  G --> H[Filter AIS and rank vessels]
  I[Simulated location and environment] --> G
  J[Simulated AIS positions] --> H
  H --> K[JSON and browser demo]
```

## Setup

Run these PowerShell commands from the project root with Python 3.12. Skip environment creation if you already have a working virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements-dev.txt
```

The dev requirements include the runtime dependencies. For GPU use, start with a compatible CUDA build of torch and torchvision instead of the CPU installation command.

## API and demo

Provide a trusted state dictionary as `best_unet.pth` in the project root. Each worker loads it once at startup.

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `index.html` locally or visit [interactive API docs](http://127.0.0.1:8000/docs). The local page uses the local API. Hosted pages use the Render URL configured in `index.html`.

```powershell
curl.exe -F "file=@scene.png" http://127.0.0.1:8000/analyze
```

| Environment variable | Default | Meaning |
| --- | --- | --- |
| MODEL_PATH | best_unet.pth | Checkpoint path |
| DEVICE | CUDA if available, otherwise CPU | PyTorch device such as cpu or cuda:0 |
| DETECTION_THRESHOLD | 0.5 | Minimum stitched probability for oil |
| MIN_AREA_PX | 100 | Total positive pixels must exceed this count |
| MAX_UPLOAD_MB | 20 | File limit in multiples of 1,048,576 bytes |

Uploads must be at least 2 pixels per side and at most 32 million pixels. The server normalizes each 256×256 tile using its valid pixels, pads edges and averages probabilities across 32-pixel overlaps. It reports processing time in seconds, simulation flags and a disclaimer on successful analysis.

`GET /health` reports model readiness and device. `GET /metrics` exposes process-local request and error counters plus inference time and count. Inference timing excludes upload decoding and vessel ranking.

## Docker

Place the checkpoint beside `docker-compose.yml`, then run the following command.

```powershell
docker compose up --build
```

Compose mounts the checkpoint read-only and exposes port 8000. The CPU container runs as a non-root user and checks `/health`. Stop it with `docker compose down`.

## Tests and benchmark

```powershell
python -m pytest -q
python -m benchmarks.ais_benchmark --rows 1000000
```

Tests use synthetic inputs and a tiny model. The benchmark times both AIS implementations on the same generated rows and checks agreement before reporting speedup.

## Training

Use matching image and mask filenames. This example writes a separate checkpoint to preserve the deployed weights. ImageNet encoder initialization may require a download.

```powershell
$train = "$HOME\Downloads\dataset\train\sentinel"
python local_train.py --image-dir "$train\image" --mask-dir "$train\label" --epochs 3 --seed 42 --batch-size 4 --learning-rate 0.0001 --checkpoint runs/unet.pth --split-file runs/split.json
```

Training saves the split filenames, logs validation loss, pooled IoU and Dice, and retains the highest validation Dice checkpoint. The default output paths are `split.json` and `best_unet.pth`. Set `--checkpoint` to avoid overwriting existing weights.

## Evaluation

```powershell
$test = "$HOME\Downloads\dataset\test\sentinel"
python evaluate.py --image-dir "$test\image" --mask-dir "$test\label" --weights best_unet.pth --batch-size 8 --min-area-px 100 --out-dir eval_results
Get-Content eval_results/results.md
```

Prefer independent validation directories via `--val-image-dir` and `--val-mask-dir`. Otherwise the evaluator samples 10% of the corresponding training folder with seed 42. This matches the new default split for unchanged files. Older checkpoints may have seen those images. The evaluator uses center crops, while the API processes the whole image.

## Results

Read the measured values from [the generated report](eval_results/results.md) after evaluation. The table below is a placeholder. The report also includes per-image means, detection counts, device and latency. Machine-readable values are in `eval_results/results.json`.

| Method | Pooled IoU | Pooled Dice | Precision | Recall | Clean-water false alarm rate |
| --- | --- | --- | --- | --- | --- |
| U-Net at 0.5 | — | — | — | — | — |
| U-Net at validation-selected threshold | — | — | — | — | — |
| Dark Otsu with opening | — | — | — | — | — |

## Limitations

- The model has two classes, oil and background. Dark water and other look-alikes can trigger false alarms on clean water.
- Area uses the largest contour and an assumed 10 m pixel size. The demo does not read geographic coordinates from image metadata.
- AIS vessels, geotransform, wind, current, release age and event time are simulated. Estimated locations and rankings cannot establish responsibility for a spill.
- Backtracking uses a simplified short-distance drift approximation. Independent geospatial and environmental data are needed for real incident analysis.
