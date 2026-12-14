"""Score the exported model and fixed baselines on unseen categories."""
import argparse
import csv
import json
from pathlib import Path
import hashlib

import cv2 as cv
import numpy as np

from tactile.core import Settings, measure, render_ink
from tactile.restore import MODEL, restore
from .data import RES, clean, scan

CFG = Settings(mode="drawing", size=RES, threshold=127, line_px=3)


def f1(a,b):
    count = int(a.sum()+b.sum())
    return float(2*np.count_nonzero(a & b)/count) if count else 1.


def methods(image, model):
    yield "line_art", (image<=127).astype(np.uint8)
    yield "otsu", cv.threshold(image,0,1,cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    yield "adaptive", cv.adaptiveThreshold(image,1,cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv.THRESH_BINARY_INV,31,12)
    yield "scan_repair", restore(image,127,model)


def evaluate(root, manifest, model, out, split="test"):
    rows = json.loads(manifest.read_text())
    groups = {s:{r["category"] for r in rows if r["split"]==s}
              for s in ["train","validation","test"]}
    if sum(map(len,groups.values())) != len(set.union(*groups.values())):
        raise ValueError("An object category crossed splits.")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate drawing.")
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for row in rows:
        if row["split"] != split:
            continue
        ink = clean(root,row)
        target = render_ink(ink,CFG) == 0
        image = scan(ink, np.random.default_rng(row["seed"]))
        for name, pred in methods(image, model):
            candidate = render_ink(pred,CFG)
            r,_ = measure(candidate,CFG)
            records.append(dict(path=row["path"], category=row["category"], method=name,
                                mask_f1=f1(ink,pred), outline_f1=f1(target,candidate==0),
                                trs=r["trs"], **r["scores"], empty=int(not np.any(candidate==0))))
    with (out/(split+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(split=split, categories=sorted(groups[split]), side_px=RES, threshold=127,
                   width_mm=CFG.width_mm, line_px=CFG.line_px,
                   model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), methods={})
    for name in dict.fromkeys(r["method"] for r in records):
        sample=[r for r in records if r["method"]==name]
        summary["methods"][name]=dict(n=len(sample), empty=sum(r["empty"] for r in sample),
                                      **{k:float(np.mean([s[k] for s in sample]))
                                         for k in ["outline_f1","mask_f1","trs"]})
    for ref in ["line_art","otsu","adaptive"]:
        new=[r for r in records if r["method"]=="scan_repair"]
        old=[r for r in records if r["method"]==ref]
        summary["methods"][ref]["outperformed_by_repair_on_f1"]=sum(a["outline_f1"]>b["outline_f1"]
                                                                    for a,b in zip(new,old))
    (out/(split+".json")).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--model",type=Path, default=MODEL)
    p.add_argument("--split", choices=["validation","test"],default="test")
    args=p.parse_args()
    cv.setNumThreads(1)
    evaluate(args.root,args.manifest,args.model,args.out,args.split)
