"""Audit the frozen dataset, reproduce every pixel and create a training contact sheet."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

import generate_dataset as gen


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_metadata(root):
    with (root / "metadata/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 300, "Expected 300 metadata rows")
    for field in ("sample_id", "signal_id", "image_path"):
        check(len({r[field] for r in rows}) == 300, f"Duplicate {field}")
    counts = Counter()
    for row in rows:
        row["snr_db"] = int(row["snr_db"])
        counts[row["label"], row["snr_db"], row["split"]] += 1
    expected = {(label, db, split): n for label in ("BPSK", "QPSK", "16-QAM")
                for db in (6, 9, 12, 15, 18)
                for split, n in (("train", 14), ("validation", 3), ("test", 3))}
    check(counts == expected, "Incorrect class, split or SNR distribution")
    rows.sort(key=lambda row: row["sample_id"])
    check(rows == list(gen.plan()), "Metadata differs from seeded assignments")
    return rows


def check_points():
    expected = {"BPSK": {(1, 0), (-1, 0)},
                "QPSK": {(i, q) for i in [-1, 1] for q in [-1, 1]},
                "16-QAM": {(i, q) for i in [-3, -1, 1, 3] for q in [-3, -1, 1, 3]}}
    for name, points in gen.POINTS.items():
        scale = {"BPSK": 1, "QPSK": np.sqrt(2), "16-QAM": np.sqrt(10)}[name]
        normalized = sorted((p.real*scale, p.imag*scale) for p in points)
        np.testing.assert_allclose(normalized, sorted(expected[name]), atol=1e-12)
        np.testing.assert_allclose(np.mean(abs(points)**2), 1, atol=1e-12)


def contact_sheet(root, rows):
    fig = Figure(figsize=(7.5, 11), facecolor="#edf3f6")
    axes = fig.subplots(5, 3)
    fig.subplots_adjust(left=.13, right=.98, top=.91, bottom=.06, wspace=.035, hspace=.07)
    fig.text(.05, .958, "Training examples   /   IQ constellations", size=17,
             color="#143e70", weight="bold")
    for i, db in enumerate(gen.LEVELS):
        for j, label in enumerate(gen.POINTS):
            row = next(r for r in rows if r["label"] == label and
                       r["snr_db"] == db and r["split"] == "train")
            ax = axes[i, j]
            with Image.open(root / row["image_path"]) as im:
                ax.imshow(im)
            ax.set_axis_off()
            if not i:
                ax.set_title(label, color="#143e70", weight="bold")
            if not j:
                ax.text(-.1, .5, f"{db} dB", transform=ax.transAxes,
                        ha="right", va="center", color="#143e70", weight="bold")
    fig.text(.05, .022, "256 symbols per image    /    I horizontal, Q vertical    /    Both axes from -2.5 to +2.5",
             color="#143e70", size=10)
    (root / "examples").mkdir(exist_ok=True)
    fig.savefig(root / "examples/constellations.png", dpi=160)


def validate(root):
    rows = read_metadata(root)
    check_points()
    files = {p.relative_to(root).as_posix() for p in (root / "dataset").rglob("*") if p.is_file()}
    check(files == {r["image_path"] for r in rows}, "Unexpected or missing dataset files")
    manifest = (root / "metadata/dataset_manifest.jsonl").read_text(encoding="utf-8")
    items = [json.loads(line) for line in manifest.splitlines()]
    check(items == [gen.example(r) for r in rows], "Manifest mismatch")
    for item in items:
        keys = {"sample_id", "image_path", "split", "instruction"}
        if item["split"] == "train":
            keys.add("target")
        check(set(item) == keys and item["instruction"] == gen.PROMPT, "Input leakage")
    with (root / "predictions/prediction_template.csv").open(encoding="utf-8-sig", newline="") as f:
        check(list(csv.reader(f)) == [["sample_id", "predicted_label", "raw_response"]] +
              [[r["sample_id"], "", ""] for r in rows if r["split"] == "test"], "Template mismatch")

    sha = hashlib.sha256
    hashes, pixels, sources = set(), set(), set()
    bank = {db: [] for db in gen.LEVELS}
    clipped = 0
    fingerprint = sha()
    for row in rows:
        path = root / row["image_path"]
        hashes.add(sha(path.read_bytes()).digest())
        clean, noise = gen.simulate(row)
        check(len(clean) == 256 and np.isin(clean, gen.POINTS[row["label"]]).all(), str(path))
        sources.add(sha(clean.tobytes()).digest())
        bank[row["snr_db"]].append((clean, noise))
        rx = clean + noise
        clipped += int(((abs(rx.real) > gen.LIMIT) | (abs(rx.imag) > gen.LIMIT)).sum())
        with Image.open(path) as image:
            image.load()
            check((image.format, image.mode, image.size) == ("PNG", "RGB", (384, 384)), str(path))
            check(not image.info, f"Unexpected PNG metadata in {path}")
            data = image.tobytes()
            pixels.add(sha(data).digest())
            fingerprint.update(data)
            check(data == gen.render(rx).tobytes(), f"Pixel replay failed for {path}")
    check(len(hashes) == len(pixels) == len(sources) == 300, "Repeated sample or signal")
    stats = {}
    for db, records in bank.items():
        clean, noise = map(np.concatenate, zip(*records))
        power = np.mean(abs(noise)**2)
        measured = 10*np.log10(np.mean(abs(clean)**2) / power)
        z = noise / np.sqrt(0.5 * 10**(-db/10))
        corr = np.corrcoef(z.real, z.imag)[0, 1]
        check(abs(measured-db) < .25 and abs(corr) < .04, f"SNR or IQ correlation at {db}")
        for axis in (z.real, z.imag):
            lag = np.corrcoef(axis[:-1], axis[1:])[0, 1]
            check(abs(axis.mean()) < .04 and abs(axis.var()-1) < .06 and abs(lag) < .04,
                  f"Noise mean, variance or serial correlation at {db}")
        stats[db] = dict(images=len(records), measured_db=round(float(measured), 4),
                         noise_power=round(float(power), 6), iq_correlation=round(float(corr), 5))
    return rows, dict(status="PASS", seed=gen.SEED, numpy=np.__version__,
                      matplotlib=matplotlib.__version__, images=len(files),
                      classes=dict(Counter(r["label"] for r in rows)),
                      splits=dict(Counter(r["split"] for r in rows)),
                      per_class_per_snr=gen.COUNTS, noise_by_snr=stats,
                      points_outside_axes=clipped, format="384x384 RGB PNG",
                      unique_files=len(hashes), unique_pixels=len(pixels),
                      unique_signal_ids=len({r["signal_id"] for r in rows}),
                      unique_clean_sequences=len(sources), pixel_replays=len(rows),
                      sorted_rgb_sha256=fingerprint.hexdigest(),
                      checks=["constellation coordinates and unit power", "exact paths and assignments",
                              "manifest fields and fixed prompt", "blank test template", "no PNG metadata",
                              "AWGN mean, variance, IQ and lag-one correlations, measured SNR"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=gen.ROOT)
    folder = parser.parse_args().root
    output = folder / "results/validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        records, report = validate(folder)
        contact_sheet(folder, records)
    except Exception as exc:
        output.write_text(json.dumps({"status": "FAIL", "error": str(exc)}), encoding="utf-8")
        raise
    summary = json.dumps(report, indent=2)
    output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
