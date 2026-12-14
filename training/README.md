# Scan repair v1

This is a supervised restoration model for dark line drawings on light paper. It predicts ink before the existing component filter, thinning and width controls. This leaves the six TRS equations unchanged. Use Photo edges for a scene or natural photograph.

## Data

The data source is [TactileNet](https://huggingface.co/datasets/GenAI-for-Tactile-Graphics/TactileNet), revision `6aaddeb9ec59113a732090c56a0c9ad6c8b35add`, by Adnan Khan, Alireza Choubineh, Mai A. Shaaban, Abbas Akkasi and Majid Komeili, [IEEE SMC 2025](https://arxiv.org/abs/2504.04722). The dataset card specifies MIT. Only the drawings under the public train directory are used. The original images are excluded from this distribution.

The manifest in [results/split.json](results/split.json) lists relative paths, file checksums, categories, split membership and scan seeds. Data preparation resizes the longest side to 384 px. It rejects very small or heavily shaded examples, drawings outside 0.9%–16% ink coverage, exact duplicates and candidates with thumbnail cosine similarity above 0.96 to a retained item. The clean target is an Otsu mask of the source illustration. This is a proxy for intended ink, with no expert review of individual pixels.

A deterministic ordering of class names by SHA-256 reserves eight categories for testing and another eight for validation. The remaining classes supply training crops. No test categories enter optimization or checkpoint selection. These are internal held-out categories from the public training folder. This evaluation uses no TactileNet expert ratings.

The input generator applies synthetic shading, faded strokes, small breaks, dust, texture, blur and noise. It uses random 96 × 96 crops, rotation and reflection for training. Evaluation uses one reproducible full simulated scan per held-out drawing. All results are specific to these corruption patterns. Real scanner and phone-camera results may differ.

## Model

A compact U-Net with two pooling stages and 23,409 trainable parameters learns from inverted grayscale. Each block uses two 3 × 3 convolutions with batch normalization and ReLU. Skip connections preserve spatial detail. Training uses AdamW, cosine learning rate decay, and binary cross-entropy plus 0.8 times Dice loss. Every 50 steps the model checks ink F1 on a fixed set of 48 validation crops. The highest validation F1 selects the checkpoint.

OpenCV loads the bundled ONNX file for offline inference. Reflection padding keeps arbitrary image sizes aligned. The default sensitivity of 127 accepts pixels with predicted ink probability at least 128/255. Raising sensitivity retains more faint marks. Large solid regions, close neighboring lines and faint intentional dots merit manual review. The model may remove or add marks.

## Reproduce

Run from the project root. To retrain, obtain the pinned dataset with Git LFS. Use the application environment or a new virtual environment. PyTorch and ONNX are only needed for training.

```sh
git clone https://huggingface.co/datasets/GenAI-for-Tactile-Graphics/TactileNet data/TactileNet
git -C data/TactileNet checkout 6aaddeb9ec59113a732090c56a0c9ad6c8b35add
git -C data/TactileNet lfs pull --include="train/**"
python -m pip install -r training/requirements.txt
python -m training.train data/TactileNet/train runs/repair --manifest training/results/split.json
python -m training.evaluate data/TactileNet/train training/results/split.json runs/repair --model runs/repair/restore.onnx
```

The training command saves weights, a learning history, the split and an ONNX export. It checks OpenCV output against PyTorch on a rectangular tensor. The app's bundled model is untouched. To evaluate the shipped weights directly, omit the training command and the `--model` option. Minor differences across library versions, CPU architectures and parallel kernels are possible.

## Measured results

Training used 675 drawings in 51 categories, with 112 drawings in eight validation categories. Optimization ran for 800 steps of 12 crops each. Validation selected step 700. The final test used 92 simulated scans in eight held-out categories (airplane, beluga whale, hat, iron, pencil, penguin, ring, train).

| Method | Mask F1 | Outline F1 | Mean TRS | Empty outputs |
| --- | ---: | ---: | ---: | ---: |
| Line art | 0.6879 | 0.6446 | 0.6665 | 1 |
| Otsu | 0.5997 | 0.5857 | 0.6786 | 0 |
| Adaptive Gaussian | 0.6042 | 0.6244 | 0.5923 | 0 |
| Scan repair | 0.9543 | 0.9288 | 0.8050 | 0 |

Scan repair exceeded the previous Line art result on outline F1 in 80 of 92 cases. Mean outline F1 changed by +0.2841. The largest single-image drop was 0.0536. Keep the original conversion available for comparison. These measurements describe simulated scan restoration and provide no evidence of actual reader performance.

The [PyTorch state dictionary](results/best.pt) contains the selected weights. To load it from the project root for further work, use the training environment and the same architecture.

```python
import torch
from training.train import Restorer

model = Restorer()
model.load_state_dict(torch.load("training/results/best.pt", map_location="cpu", weights_only=True))
model.eval()
```

## Evaluation protocol

- Mask F1 measures overlap of predicted ink with the clean binary target before rendering.
- Outline F1 measures exact ink-pixel overlap after applying identical component cleanup, thinning and three-pixel dilation to predictions and clean targets. It penalizes added and missing strokes. White background pixels earn no credit.
- TRS uses the same six metrics, 99.84 mm print width and 384 px longest side for all methods. The arithmetic mean is calculated across images for each metric.
- The comparisons are the previous Line art converter at threshold 127, per-image Otsu thresholding, and adaptive Gaussian thresholding with a 31-pixel neighborhood and offset 12. All use the same renderer. TRS is separate from the training loss.

Inspect [individual results](results/test.csv), the [summary](results/test.json) and the [training history](results/training.json). Recheck with truly captured scans and tactile readers before relying on the result for accessibility.
