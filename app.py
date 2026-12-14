"""Local interactive application. The server does not persist uploads."""
import argparse
from dataclasses import replace
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from flask import Flask, jsonify, request, send_file
from waitress import serve

from tactile.core import Settings, load, png, resize, run
from tactile.views import diagnostics

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=32 * 1024 * 1024,
                  TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"])


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/example/<name>")
def sample(name):
    if name not in ("Monarch.png", "Orbit.png", "City.png", "Coffee.jpg", "Faded.png"):
        return "Unknown example", 404
    return send_file(ROOT / "examples" / name)


@app.errorhandler(413)
def large_file(_):
    return jsonify(error="The combined file size must be under 32 MB."), 413


@app.post("/analyze")
@app.post("/export")
def analyze():
    if request.headers.get('Sec-Fetch-Site') == 'cross-site':
        return jsonify(error="Please use the local app."), 403
    try:
        cfg = Settings(**json.loads(request.form.get("settings", "{}")))
        source = load(request.files["image"].stream)
        reference = load(request.files["reference"].stream) if "reference" in request.files else None
        report, maps, candidate = run(source, cfg, reference)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return jsonify(error=str(exc) if isinstance(exc, ValueError) else "Check the image and settings."), 400
    mm = report["measurements"]["mm_per_px"]
    images = diagnostics(maps, mm)
    images["candidate"] = png(candidate, mm)
    if cfg.mode == "restore":
        base, _, line_art = run(source, replace(cfg, mode="drawing", threshold=127))
        images["baseline"] = png(line_art, mm)
        report["line_art_baseline"] = dict(threshold=127, trs=base["trs"], warning=base["warning"])
    if request.path == "/export":
        out = io.BytesIO()
        with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
            z.writestr("results.json", json.dumps(report, indent=2, allow_nan=False))
            for key, data in images.items():
                z.writestr(key + ".png", data)
        out.seek(0)
        return send_file(out, download_name="tactile-analysis.zip", as_attachment=True)
    images["source"] = png(resize(source, 1280) if max(source.shape[:2]) > 1280 else source)
    return jsonify(report=report, images={k: "data:image/png;base64," +
                                         base64.b64encode(v).decode() for k, v in images.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print(f"Tactile Studio is running at http://127.0.0.1:{args.port}", flush=True)
    serve(app, host="127.0.0.1", port=args.port, threads=3, max_request_body_size=34*1024*1024)
