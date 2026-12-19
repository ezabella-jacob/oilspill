## Results

**Segmentation quality** (839 held-out test patches, threshold 0.5)

| Method | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| U-Net (ResNet18 encoder) | 0.720 | 0.837 | 0.846 | 0.828 |
| Otsu dark-spot baseline | 0.488 | 0.656 | 0.629 | 0.685 |

Pooled over all pixels. Per-image mean: IoU 0.634, Dice 0.745.

**Performance** (CPU, Docker Desktop on a development laptop)

| Measure | Result |
|---|---|
| Model | 14.3M parameters, 57 MB |
| Forward pass, 256x256 patch | 115 ms mean, 130 ms p95 |
| Full `/analyze` request | 120 ms median, 190 ms p95 (20 requests) |
| AIS candidate search, 1M records | 8.69 s -> 0.43 s (20x faster, vectorized) |

**Tests:** 16 automated tests, run in CI.

## Limitations

- On clean-water patches the model raises false alarms (11 of 34 clean test
  patches, 32%). The test set has only 34 clean patches, so this estimate is noisy.
- Binary detection only; look-alike phenomena are not a separate class.
- Tuning the threshold on validation data (0.30) did not improve test results.
- Location, AIS vessels, wind, current and timing in the demo are simulated;
  vessel rankings illustrate the method and cannot establish responsibility.
- Area estimates assume a 10 m pixel size because the training patches carry no
  geographic metadata.
