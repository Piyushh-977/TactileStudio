import csv
import hashlib
import io
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from app import app
from tactile.core import Settings, load, run
from tactile.restore import MODEL, restore
from training.evaluate import f1

BASE = Path(__file__).resolve().parents[1]
RECORD = BASE / 'training' / 'results'


class RepairTests(unittest.TestCase):
    def test_dimensions_and_sensitivity(self):
        for h, w in [(137, 91), (133, 270), (320, 512)]:
            img = np.full((h,w), 180, np.uint8)
            cv.circle(img,(w//2,h//2),30,65,4)
            lower = restore(img,90)
            higher = restore(img,160)
            self.assertEqual(higher.shape,img.shape)
            self.assertTrue(np.all(higher>=lower))
            self.assertGreater(higher.sum(), 0)
            self.assertLess(higher.mean(),.2)
        self.assertFalse(np.any(restore(np.full((193,192),255,np.uint8),127)))

    def test_example(self):
        faded=load(BASE/"examples/Faded.png")
        target=run(load(BASE/"examples/Orbit.png"),Settings(mode="drawing"))[2]==0
        old=run(faded,Settings(mode="drawing"))[2]==0
        report,_,candidate=run(faded,Settings(mode="restore"))
        self.assertEqual(report["model"],"scan-repair-v1")
        self.assertEqual(set(np.unique(candidate)), {0,255})
        self.assertGreater(f1(target, candidate==0),f1(target,old))

    def test_otsu(self):
        rgb=load(BASE/"examples/Faded.png")
        r,_,a=run(rgb,Settings(mode="otsu",threshold=12))
        _,_,b=run(rgb,Settings(mode="otsu",threshold=250))
        self.assertTrue(0 < r["auto_threshold"] < 255)
        self.assertTrue(np.array_equal(a,b))

    def test_web_export(self):
        client=app.test_client()
        img=client.get("/example/Faded.png")
        with img:
            raw=client.post("/export", data=dict(image=(io.BytesIO(img.data),"Faded.png"),
                                                settings=json.dumps(dict(mode="restore"))))
        self.assertEqual(raw.status_code,200)
        with ZipFile(io.BytesIO(raw.data)) as z:
            r=json.loads(z.read("results.json"))
            self.assertEqual(r["line_art_baseline"]["threshold"],127)
            self.assertEqual(r["settings"]["mode"],"restore")
            self.assertIn("baseline.png",z.namelist())
            self.assertNotEqual(z.read("ink.png"),z.read("baseline.png"))

    def test_benchmark_integrity(self):
        rows=json.loads((RECORD/"split.json").read_text())
        self.assertEqual(len(rows),len({r["sha256"] for r in rows}))
        groups=[{r["category"] for r in rows if r["split"]==s} for s in ("train","validation","test")]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        stats=json.loads((RECORD/"test.json").read_text())
        self.assertEqual(stats["model_sha256"],hashlib.sha256(MODEL.read_bytes()).hexdigest())
        with (RECORD/"test.csv").open(newline="") as f:
            results=list(csv.DictReader(f))
        for method, summary in stats["methods"].items():
            selection=[r for r in results if r["method"]==method]
            self.assertEqual({r["path"] for r in selection},{r["path"] for r in rows if r["split"]=="test"})
            self.assertEqual(len(selection),summary["n"])
            for key in ("mask_f1","outline_f1","trs"):
                self.assertAlmostEqual(summary[key],np.mean([float(r[key]) for r in selection]))
