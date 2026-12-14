# Tactile Studio

Generate a raised-line candidate from an image, measure its Tactile Readability Score (TRS), and inspect the pixels behind each result. Everything runs locally. This is an independent implementation of the six-score method in Piyush Sharma’s *Tactile Image Generation and Evaluation*, NIT Meghalaya, July 2026, chapters 3–6.

## Trained scan repair

Open [the repair demo](http://127.0.0.1:8765/?v=2#repair) while the server is running, or choose **Examples → Faded drawing**. For your own sketch, upload it and choose **Conversion → Scan repair · AI**. Use **Compare with Line art** to see the previous converter on the left and the network output on the right. The baseline stays at threshold 127.

For drawings with a clear separation between paper and ink, try **Auto ink · Otsu** (CLI `--mode otsu`). It chooses a single threshold automatically.

The compact U-Net learns to restore line drawings with simulated uneven illumination, fading, dust and blur. The model is included in `tactile/models/restore.onnx` and runs locally via OpenCV. Read the [model card and retraining instructions](training/README.md) for the data split, results and limitations. Check the output against your original before embossing.

```sh
python -m tactile score examples/Faded.png --mode restore -o results/repaired
```

## Run the app

On a Mac, double-click **Start Tactile Studio.command**. The launcher opens [the local app](http://127.0.0.1:8765/) when the server is ready. Keep the terminal open and press Control-C to stop it. First setup requires Python and internet access to install packages. The first import of scientific libraries can take a minute.

For a manual setup, start a terminal in this directory. Use Python 3.11–3.14. On macOS or Linux run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows PowerShell run

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8765/. If the port is occupied, use `python app.py --port 8766` and open the corresponding address. The tested environment was macOS arm64 with Python 3.14.6. Exact versions are in `requirements-tested.txt`. The standard requirements file allows compatible wheels on other platforms.

## Try a complete evaluation

1. Choose **Examples → Monarch**. Drag the divider with a pointer or use the arrow keys. The left side shows the source. The right side shows the binary ink mask.
2. Adjust threshold and line width. Choose **Photo edges** for a photograph, **Line art** for dark strokes, **Silhouette** for outer contours, or **Binarize** for simple thresholding. **Evaluate as is** preserves grayscale for binarity analysis. Uploaded images default to Photo edges.
3. Open **Calibration**. Enter the physical width of the printed image, excluding page margins. The default 99.84 mm corresponds to 0.195 mm/px at 512 pixels wide. A 200 mm graphic at 1024 pixels wide gives 0.1953125 mm/px. The longest side controls processing resolution. Portrait images use their actual resized width.
4. Select any score or diagnostic tile to see the measurements. Check red endpoints, small components, and tight gaps. Open **Add SSIM reference** for a separate visual comparison with a registered target of the same aspect ratio.
5. Choose **Export results**. The PNG is the binary mask and includes print density metadata. The JSON records settings, full-precision scores and measurements. The ZIP also contains the grayscale candidate and six diagnostic PNGs. Scan repair includes the Line art baseline as an additional PNG. Print at the calibrated width and verify the physical dimensions because print tools can override DPI.

Accepted formats are PNG, JPEG, WebP, BMP and TIFF. The first frame is used. Transparencies are composited onto white. Limits are 24 megapixels per image, at least 8 pixels per side, a 12 to 1 maximum aspect ratio and 32 MB per request including the reference. The server binds to loopback. The app does not save uploads.

## Command line

Run in an environment with the dependencies installed. CLI defaults to evaluating the source. Subfolders are skipped. A corrupt input writes an error row and other files continue. Use a fresh output directory for each experiment.

```sh
# Reproduce the first web example
python -m tactile score examples/Monarch.png --mode drawing --threshold 90 --line-px 3 -o results/monarch

# Generate outlines from photos
python -m tactile score examples/Coffee.jpg --mode edges --threshold 70 -o results/coffee

# Score a folder and compare each image with the same reference
python -m tactile score examples/benchmark --reference examples/benchmark/clean.png -o results/comparison --csv-only

# Use another physical scale
python -m tactile score examples/Orbit.png --width-mm 200 --size 1024 -o results/orbit
python -m tactile score --help
```

A reference directory can contain a matching filename for each source. Each normal run creates `scores.csv` plus one directory per image. Use `--csv-only` to skip diagnostic rendering for large batches. The raw inputs are left unchanged.

## Reproduce the benchmark

```sh
python benchmark.py
python -m unittest discover -s tests -v
```

The benchmark creates seven synthetic graphics in `benchmark-results/`. Scores from a completed run are bundled in [the comparison CSV](examples/benchmark/analysis/scores.csv). All seven images are generated by the included script. Their values are independent measurements, not published validation data.

| Image | TRS | SSIM vs clean | Diagnostic result |
| --- | ---: | ---: | --- |
| Clean circles | 0.9852 | 1.0000 | Closure 1.000 |
| Broken circles | 0.7844 | 0.9880 | Closure 0.000 |
| Narrow gaps | 0.8845 | 0.9237 | Spacing 0.503 |
| Thin outlines | 0.6875 | 0.8924 | Stroke 0.780 |
| Tiny marks | 0.5151 | 0.7293 | Feature 0.651 |
| Dense fill | 0.6316 | 0.6071 | Clutter 0.000 |
| Gray background | 0.8185 | 0.9794 | Binarity 0.000 |

For a demonstration, compare the clean and broken circles. SSIM stays near one because relatively few pixels change. The breaks introduce enough loose ends to reduce closure to zero. A flaw can affect multiple metrics.

## How scoring works

`tactile/core.py` loads RGB images, preserves aspect ratio, converts to grayscale and treats pixels at or below the threshold as ink. The generator uses OpenCV filtering, Canny edges or binary contours, component cleanup, thinning and dilation depending on mode. The line width setting is the dilation kernel size in pixels. Diagonal and curved lines can have different measured widths.

TRS is the unrounded arithmetic mean of exactly six terms. The text and equation 3.5 specify these six. A seventh Content bar in some figures lacks a mathematical definition and is excluded. SSIM uses grayscale with data range 255 and remains separate. The following defaults are parameters from the report.

| Metric | Computation |
| --- | --- |
| Spacing | Skeletonize background gaps. Use twice the Euclidean distance to ink, keeping gaps under four times the minimum. Subtract the fraction of narrow samples relative to total ink skeleton length from 1 and clamp at 0. Minimum gap 3.2 mm. |
| Stroke | Sample twice the ink distance transform on the skeleton. Multiply capped median adequacy against 0.5 mm by one minus the coefficient of variation, clamped at 0. |
| Closure | Count skeleton pixels with one of eight neighbors. Subtract endpoints divided by twice the larger of 1 and skeleton length / 100 from 1. Clamp at 0. |
| Feature | Fraction of ink area belonging to eight-connected components at least 3 × 3 mm² in area. |
| Clutter | Full credit for 2%–12% ink coverage. Linear falloff to 0 at 0% and 24%. |
| Binarity | Subtract 2.5 times the fraction of grayscale pixels in the inclusive band 40–215 from 1 and clamp at 0. |

Thinning uses scikit-image Zhang–Suen skeletonization. Distance transforms use OpenCV L2 with a 5 × 5 mask. The pixel-center distance convention makes a single isolated one-pixel line measure two pixels under the report’s 2 × distance equation. This differs from the hand-worked half-pixel illustration. The app raises a warning for all-white or all-black masks and sets unsupported spacing, stroke and closure terms to zero.

## Optional expert calibration

Collect independent pass/fail reviews and create a UTF-8 CSV with headers `image,label`. Each image path is relative to the CSV directory. Use 1 for pass and 0 for fail. Each image should appear once. No expert labels or fitted weights are bundled.

```sh
python -m tactile fit labels.csv -o weights.json
python -m tactile score examples --model weights.json -o results/calibrated
```

The fitter uses regularized logistic regression with a bias. The JSON stores the six coefficients, settings, sample count and cross-validated ROC AUC. It uses up to five stratified folds depending on minority sample size. AUC is omitted as a number when there are insufficient examples. Both classes are required. Scoring checks settings against the fitted model and adds the pass probability in a separate CSV column. Use held-out data for performance claims. Avoid placing variants of the same source in different validation folds.

## Python integration

```python
from tactile.core import Settings, load, run

report, maps, candidate = run(load("examples/Orbit.png"), Settings())
print(report["trs"], report["scores"])
validation_penalty = 1.0 - report["trs"]
```

Use this penalty for evaluation, model selection or a black-box search. It has no automatic gradient through the discrete OpenCV and NumPy operations. A differentiable surrogate and end-to-end GAN training were future work in the source report. The included neural network restores scans of existing drawings. Generating tactile graphics from arbitrary photographs still uses classical edge extraction.

## Boundaries and credits

TRS measures structure. A high score cannot establish whether a graphic preserves the intended meaning, works on a specific embosser, or is understandable by touch. Skeletonization can add branches, diagonal gaps and artificial endpoints. Resolution affects results. Validate output with tactile readers before use.

The Monarch artwork and geometric fixtures were created for this project. The coffee photograph is by Rachel Michetti, courtesy of Pikolo Espresso Bar, CC0, distributed through scikit-image. Interface icons are from Lucide with [license and attribution](static/LUCIDE-LICENSE.txt).
