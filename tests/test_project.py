import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import cv2 as cv
import numpy as np
from PIL import Image

from app import app
from benchmark import fixtures
from tactile.core import Settings, load, measure, run, png, coverage_score, KEYS
from tactile.__main__ import batch, fit, predict

ROOT = Path(__file__).resolve().parents[1]
CFG = Settings()


def white():
    return np.full((512, 512), 255, np.uint8)


class Scores(unittest.TestCase):
    def test_report_parallel_lines(self):
        for gap, target in [(10, .5), (20, 1)]:
            image = white()
            image[150:153] = image[153+gap:156+gap] = 0
            report = measure(image, CFG)[0]
            self.assertAlmostEqual(report["scores"]["spacing"], target, delta=.02)
            self.assertEqual(report["measurements"]["endpoints"], 4)

    def test_width_and_closure(self):
        img = white()
        img[100, 100:400] = 0
        r = measure(img, CFG)[0]
        self.assertEqual(r["measurements"]["endpoints"], 2)
        self.assertAlmostEqual(r["scores"]["closure"], 2/3)
        self.assertAlmostEqual(r["scores"]["stroke"], 2*.195/.5)
        self.assertLess(measure(img, Settings(width_mm=50))[0]["scores"]["stroke"], .5)
        img = white()
        cv.circle(img, (240, 240), 100, 0, 3)
        self.assertEqual(measure(img, CFG)[0]["scores"]["closure"], 1.)
        img[230:250, 330:350] = 255
        self.assertEqual(measure(img, CFG)[0]["measurements"]["endpoints"], 2)

    def test_area_weighting(self):
        img = white()
        img[10:30, 10:30] = img[50:60, 50:60] = 0
        r = measure(img, CFG)[0]
        self.assertEqual(r["measurements"]["small"], 1)
        self.assertAlmostEqual(r["scores"]["feature"], .8)

    def test_coverage_boundaries(self):
        for ink, target in [(0, 0), (.01, .5), (.02, 1), (.12, 1), (.20, 1/3), (.24, 0), (1, 0)]:
            self.assertAlmostEqual(coverage_score(ink, .02, .12), target)

    def test_gray_limits(self):
        img = np.full((100, 100), 216, np.uint8)
        img[:5] = 40
        img[5:10] = 215
        img[10:20] = 39
        r = measure(img, CFG)[0]
        self.assertAlmostEqual(r["scores"]["binarity"], .75)
        self.assertAlmostEqual(r["trs"], sum(r["scores"].values())/6)
        self.assertEqual(tuple(r["scores"]), KEYS)

    def test_degenerate(self):
        for gray in (0, 255):
            r = measure(np.full((100, 100), gray, np.uint8), CFG)[0]
            self.assertTrue(r["warning"])
            self.assertTrue(0 <= r["trs"] < .5)
            json.dumps(r, allow_nan=False)

    def test_fixture_failures(self):
        results = {k:measure(img, CFG)[0] for k,img in fixtures()}
        for key, metric in zip(["narrow", "thin", "broken", "specks", "dense", "shaded"], KEYS):
            self.assertLess(results[key]["scores"][metric], results["clean"]["scores"][metric])
            self.assertLess(results[key]["trs"], results["clean"]["trs"])


class Pipeline(unittest.TestCase):
    def test_generate(self):
        rgb = load(ROOT/"examples/Monarch.png")
        for mode in ("edges", "binary", "drawing", "silhouette"):
            r, _, candidate = run(rgb, Settings(mode=mode, threshold=90))
            self.assertEqual(candidate.shape, (320, 512))
            self.assertEqual(set(np.unique(candidate)), {0, 255})
            self.assertEqual(r["scores"]["binarity"], 1)
            self.assertAlmostEqual(r["measurements"]["mm_per_px"], .195)
        self.assertLess(run(rgb, CFG)[0]["scores"]["binarity"], 1)

    def test_transparent(self):
        rgb = load(io.BytesIO(png(np.zeros((100, 200, 4), np.uint8))))
        self.assertTrue((rgb == 255).all())

    def test_ssim(self):
        rgb = load(ROOT/"examples/Orbit.png")
        self.assertAlmostEqual(run(rgb, CFG, rgb)[0]["ssim"], 1.)
        with self.assertRaises(ValueError):
            run(rgb, CFG, rgb[:200])

    def test_calibration_and_batch(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            labels = ["image,label"]
            for i in range(10):
                img = white()
                cv.circle(img, (230, 250), 46 + i*8, 0, 4)
                if i < 5:
                    img[:230] = 180
                (folder/f"{i}.png").write_bytes(png(img))
                labels.append(f"{i}.png,{int(i>=5)}")
            (folder/"labels.csv").write_text("\n".join(labels))
            model = fit(folder/"labels.csv", folder/"model.json", CFG)
            self.assertEqual(model["folds"], 5)
            self.assertTrue(0 <= model["mean_roc_auc"] <= 1)
            self.assertAlmostEqual(predict(dict(weights=dict.fromkeys(KEYS,0), bias=0), dict.fromkeys(KEYS,1)), .5)
            out = folder/"out"
            self.assertEqual(batch(folder, out, CFG, model=model, details=False), 0)
            self.assertEqual(len((out/"scores.csv").read_text().splitlines()), 11)
            with self.assertRaises(ValueError):
                batch(folder, out, Settings(size=256), model=model)

    def test_api_validation(self):
        client = app.test_client()
        self.assertEqual(client.post("/analyze", data={"image":(io.BytesIO(b"bad"), "test.png")}).status_code,400)
        for invalid in ({"size":1}, {"width_mm":0}, {"rho_hi":.001}, {"mode":"invalid"}, {"threshold":float("nan")}):
            self.assertEqual(client.post("/analyze", data={"settings":json.dumps(invalid)}).status_code,400)

    def test_api_download(self):
        client = app.test_client()
        def upload():
            return dict(image=(io.BytesIO((ROOT/"examples/Orbit.png").read_bytes()),"Orbit.png"))
        result = client.post("/analyze", data=upload()).get_json()
        self.assertEqual(len(result["images"]), 8)
        raw = client.post("/export", data=upload())
        with zipfile.ZipFile(io.BytesIO(raw.data)) as z:
            self.assertEqual(json.loads(z.read("results.json")), result["report"])
            self.assertEqual(len(z.namelist()), 8)
            img = Image.open(io.BytesIO(z.read("ink.png")))
            self.assertAlmostEqual(img.info["dpi"][0], 25.4 / .195, delta=.02)


if __name__ == "__main__":
    unittest.main()
