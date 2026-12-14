"""Batch scoring, paired SSIM and optional expert calibration."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from .core import KEYS, Settings, load, png, run
from .views import diagnostics

EXTENSIONS = {".jpg", ".jpeg", ".webp", ".png", ".tiff", ".tif", ".bmp"}


def fit(labels, out, cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    X, y, seen = [], [], set()
    with labels.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            path = (labels.parent / row["image"]).resolve()
            if path in seen:
                raise ValueError(f"Duplicate calibration image: {path}")
            seen.add(path)
            if row["label"] not in ("0", "1"):
                raise ValueError("Labels must be 0 or 1.")
            scores = run(load(path), cfg)[0]["scores"]
            X.append([scores[k] for k in KEYS])
            y.append(int(row["label"]))
    if len(set(y)) != 2:
        raise ValueError("Calibration requires examples of both classes.")
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    folds = min(5, y.count(0), y.count(1))
    auc = None
    if folds >= 2:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        auc = float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())
    model = dict(weights=dict(zip(KEYS, clf.coef_[0].tolist())), bias=float(clf.intercept_[0]),
                 settings=asdict(cfg), images=len(y), folds=folds if auc is not None else 0,
                 mean_roc_auc=auc)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(json.dumps(model, indent=2))
    return model


def predict(model, scores):
    z = model["bias"] + sum(model["weights"][k] * scores[k] for k in KEYS)
    return float(np.exp(-np.logaddexp(0, -z)))


def batch(source, out, cfg, reference=None, model=None, details=True):
    if model and model["settings"] != asdict(cfg):
        raise ValueError("Use the same settings as the fitted model.")
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        paths = [source] if source.is_file() else []
    if not paths:
        raise ValueError("No supported images found.")
    if source.resolve() == out.resolve():
        raise ValueError("Choose an output folder separate from your source.")
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["image", "trs", *KEYS, "ssim", "calibrated", "warning", "error"])
        writer.writeheader()
        for path in paths:
            ref = reference / path.name if reference and reference.is_dir() else reference
            name = path.name
            if name.startswith(("=", "+", "-", "@", "\t", "\r")):
                name = "'" + name
            try:
                report, maps, candidate = run(load(path), cfg, load(ref) if ref else None)
                if model:
                    report["calibrated"] = predict(model, report["scores"])
                if details:
                    folder = out / (path.name + ".results")
                    folder.mkdir(exist_ok=True)
                    mm = report["measurements"]["mm_per_px"]
                    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    (folder / "candidate.png").write_bytes(png(candidate, mm))
                    for key, img in diagnostics(maps, mm).items():
                        (folder / (key + ".png")).write_bytes(img)
                writer.writerow(dict(image=name, trs=report["trs"], **report["scores"],
                                     ssim=report.get("ssim"), calibrated=report.get("calibrated"),
                                     warning=report["warning"]))
                print(f'{path.name}   TRS {report["trs"]:.4f}')
            except (ValueError, OSError) as exc:
                failed += 1
                writer.writerow(dict(image=name, error=str(exc)))
                print(f"{path.name}: {exc}", file=sys.stderr)
    return failed


def main():
    parser = argparse.ArgumentParser(prog="python -m tactile")
    commands = parser.add_subparsers(dest="action", required=True)
    score = commands.add_parser("score", help="Evaluate a file or folder")
    score.add_argument("--reference", type=Path, help="Aligned image or folder of matching names")
    score.add_argument("--model", type=Path, help="JSON from fit")
    score.add_argument("--csv-only", action="store_true")
    train = commands.add_parser("fit", help="Fit logistic weights on an image,label CSV")
    for cmd in [score, train]:
        cmd.add_argument("source", type=Path)
        cmd.add_argument("-o", "--out", type=Path, required=True)
        for key, default in asdict(Settings()).items():
            arg = "--" + key.replace("_", "-")
            if key == "invert":
                cmd.add_argument(arg, action="store_true")
            elif key == "mode":
                cmd.add_argument(arg, default=default, choices=["evaluate", "edges", "drawing", "binary", "silhouette", "restore", "otsu"])
            else:
                cmd.add_argument(arg, type=type(default), default=default, help=f"default {default}")
    args = parser.parse_args()
    try:
        cfg = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
        if args.action == "fit":
            if args.out.suffix.lower() != ".json":
                parser.error("Choose a .json destination for the fitted weights.")
            fit(args.source, args.out, cfg)
        else:
            model = json.loads(args.model.read_text()) if args.model else None
            return int(bool(batch(args.source, args.out, cfg, args.reference, model, not args.csv_only)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
