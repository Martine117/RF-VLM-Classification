"""Create one independent, symbol-rate IQ scatter plot per sample."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261226
N_SYMBOLS = 256
LEVELS = (6, 9, 12, 15, 18)
COUNTS = {"train": 14, "validation": 3, "test": 3}
SIZE, LIMIT = 384, 2.5
PROMPT = ("Which modulation is shown in this IQ constellation? "
          "Reply with exactly one label: BPSK, QPSK, or 16-QAM.")
POINTS = {
    "BPSK": np.array([-1, 1], dtype=complex),
    "QPSK": np.array([i + 1j*q for i in (-1, 1) for q in (-1, 1)]) / np.sqrt(2),
    "16-QAM": np.array([i + 1j*q for i in (-3, -1, 1, 3)
                        for q in (-3, -1, 1, 3)]) / np.sqrt(10),
}


def plan():
    """Shuffle assignments before naming, so IDs do not encode class or SNR."""
    cells = [(label, db, split) for label in POINTS for db in LEVELS
             for split, count in COUNTS.items() for _ in range(count)]
    np.random.default_rng([SEED, 0]).shuffle(cells)
    for k, (label, db, split) in enumerate(cells, 1):
        sid = f"sample_{k:03d}"
        yield dict(sample_id=sid, image_path=f"dataset/{split}/{sid}.png",
                   label=label, split=split, signal_id=f"signal_{k:03d}", snr_db=db)


def simulate(row):
    """SNR is Es/N0 with unit *expected* symbol power, including for 16-QAM."""
    index = int(row["signal_id"].split("_")[1])
    symbols, noise = np.random.SeedSequence([SEED, index]).spawn(2)
    clean = np.random.default_rng(symbols).choice(POINTS[row["label"]], N_SYMBOLS)
    sigma = np.sqrt(10 ** (-float(row["snr_db"]) / 10) / 2)
    i, q = np.random.default_rng(noise).standard_normal((2, N_SYMBOLS))
    return clean, sigma * (i + 1j*q)


def render(received):
    """Only IQ positions enter the renderer. The RGB buffer has no PNG text tags."""
    fig = Figure(figsize=(4, 4), dpi=SIZE // 4, facecolor="white", layout="none")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set(xlim=(-LIMIT, LIMIT), ylim=(-LIMIT, LIMIT), aspect="equal")
    ax.scatter(received.real, received.imag, marker="o", s=14, c="#143e70",
               alpha=0.78, linewidths=0, edgecolors="none", antialiased=True)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())


def example(row):
    item = {key: row[key] for key in ("sample_id", "image_path", "split")}
    item["instruction"] = PROMPT
    if row["split"] == "train":
        item["target"] = row["label"]
    return item


def generate(root):
    rows = list(plan())
    meta = root / "metadata"
    files = [meta / "metadata.csv", meta / "dataset_manifest.jsonl",
             root / "predictions/prediction_template.csv"]
    for path in files + [root / row["image_path"] for row in rows]:
        if path.exists():
            raise FileExistsError(f"{path} exists. Use --root with a fresh directory.")
    for folder in [meta, root / "predictions", *(root / "dataset" / s for s in COUNTS)]:
        folder.mkdir(exist_ok=True, parents=True)
    for row in rows:
        clean, noise = simulate(row)
        render(clean + noise).save(root / row["image_path"])
    with files[0].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with files[1].open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            print(json.dumps(example(row)), file=f)
    with files[2].open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sample_id", "predicted_label", "raw_response"])
        writer.writerows([row["sample_id"], "", ""] for row in rows if row["split"] == "test")
    print(f"Generated {len(rows)} images in {root / 'dataset'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    generate(parser.parse_args().root)
