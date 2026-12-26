"""Score two complete sets of predictions with strict, ID-aligned scoring."""
import argparse
import csv
from pathlib import Path
import shutil
from uuid import uuid4

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from generate_dataset import ROOT, POINTS, PROMPT
from validate_dataset import read_metadata

LABELS = list(POINTS)
COLUMNS = LABELS + ["INVALID"]
MODELS = ["baseline", "finetuned"]
COLORS = ["#21557b", "#08796b"]
DEMO_IDS = {"sample_" + x for x in "011 013 006 014 026 015 010 036 029".split()}
FIELDS = ["sample_id", "predicted_label", "raw_response"]


def ground_truth(demo=False):
    data = pd.DataFrame(read_metadata(ROOT)).set_index("sample_id")
    if demo:
        return data[data.split == "train"].loc[sorted(DEMO_IDS)]
    return data[data.split == "test"]


def align(truth, path):
    """Schema/coverage errors abort. Unusable responses remain in the denominator."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError(f"{path}: expected header {FIELDS}")
        records = []
        for record in reader:
            if len(record) != 3:
                raise ValueError(f"{path}: malformed CSV near line {reader.line_num}")
            records.append(record)
    pred = pd.DataFrame(records, columns=FIELDS).set_index("sample_id")
    duplicate = pred.index[pred.index.duplicated()].tolist()
    missing = truth.index.difference(pred.index).tolist()
    extra = pred.index.difference(truth.index).tolist()
    if duplicate or missing or extra:
        raise ValueError(f"{path}: duplicates={duplicate}, missing={missing}, unexpected={extra}")
    if (pred.predicted_label.str.strip() == "").all() and (pred.raw_response.str.strip() == "").all():
        raise ValueError(f"{path}: blank template. Mark empty generations INVALID.")
    df = truth.join(pred, validate="one_to_one")
    label = df.predicted_label.str.strip().str.upper()
    raw = df.raw_response.str.strip().str.upper()
    df["reason"] = np.select(
        [~raw.isin(LABELS), ~label.isin(LABELS), raw != label],
        ["invalid response", "invalid label", "label mismatch"], default="")
    df["prediction"] = label.where(df.reason == "", "INVALID")
    df["correct"] = df.label == df.prediction
    return df


def scores(data):
    # Explicit labels give the three modulations equal weight. INVALID is only an output.
    report = classification_report(data.label, data.prediction, labels=LABELS,
                                   output_dict=True, zero_division=0)
    macro = report["macro avg"]
    overall = {"accuracy": accuracy_score(data.label, data.prediction),
               "macro_precision": macro["precision"], "macro_recall": macro["recall"],
               "macro_f1": macro["f1-score"]}
    return overall, report


def matrix(data):
    counts = confusion_matrix(data.label, data.prediction, labels=COLUMNS)[:3]
    return pd.DataFrame(counts, index=pd.Index(LABELS, name="true_label"), columns=COLUMNS)


def representatives(subset):
    """Cycle through distinct true/predicted pairs before repeating a pair."""
    ordered = subset.sort_index()
    rank = ordered.groupby(["label", "prediction"]).cumcount()
    return ordered.loc[rank.sort_values(kind="stable").index[:6]]


def save_examples(data, folder, title):
    for correct, kind in [(True, "correct"), (False, "incorrect")]:
        subset = data[data.correct == correct]
        subset[["image_path", "snr_db", "label", "prediction", "reason"]].to_csv(folder / f"{kind}.csv")
        ncols = min(3, max(1, len(subset)))
        nrows = 1 if len(subset) <= 3 else 2
        fig = Figure(figsize=(max(5, ncols*2.8), 3*nrows+.4), layout="constrained")
        fig.suptitle(f"{title}\n{kind.capitalize()}  /  showing {min(6, len(subset))} of {len(subset)}")
        axes = fig.subplots(nrows, ncols, squeeze=False).flatten()
        for ax in axes:
            ax.set_axis_off()
        if subset.empty:
            fig.text(.5, .5, "No examples in this category", ha="center")
        for ax, (sid, row) in zip(axes, representatives(subset).iterrows()):
            with Image.open(ROOT / row.image_path) as image:
                ax.imshow(image)
            ax.set_title(f"{sid}   {row.snr_db} dB\nTrue {row.label}   Pred {row.prediction}", fontsize=10)
        fig.savefig(folder / f"{kind}.png", dpi=130)


def save_model(data, folder, title):
    folder.mkdir()
    data.reset_index().to_json(folder / "responses.jsonl", orient="records", lines=True)
    metrics, report = scores(data)
    pd.DataFrame({k: report[k] for k in LABELS}).T.to_csv(folder / "per_class.csv", index_label="label")
    with (folder / "classification_report.txt").open("w", encoding="utf-8") as f:
        print(title, file=f)
        print(classification_report(data.label, data.prediction, labels=LABELS,
                                    digits=4, zero_division=0), file=f)
        print(f"Accuracy including invalid responses: {metrics['accuracy']:.4f}", file=f)
        print(f"Invalid: {sum(data.prediction == 'INVALID')} / {len(data)}", file=f)
    cm = matrix(data)
    cm.to_csv(folder / "confusion_matrix.csv")
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    maximum = data.label.value_counts().max()
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=maximum)
    ax.set(xticks=range(4), xticklabels=COLUMNS, yticks=range(3), yticklabels=LABELS,
           xlabel="Predicted label", ylabel="True label", title=title)
    for (i, j), n in np.ndenumerate(cm.values):
        ax.text(j, i, str(n), ha="center", va="center", color="white" if n > maximum/2 else "black")
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    save_examples(data, folder, title)
    return metrics


def save_review(frames, comparison, out, demo):
    """Use observed counts for the report. Model explanations cannot establish causes."""
    base, tuned = (frames[m] for m in MODELS)
    paired = base[["image_path", "label", "snr_db"]].copy()
    for model, frame in frames.items():
        paired[model] = frame.prediction
        paired[model + "_reason"] = frame.reason
    paired["outcome"] = np.select(
        [base.correct & tuned.correct, ~base.correct & tuned.correct, base.correct & ~tuned.correct],
        ["both correct", "corrected", "regressed"], default="both wrong")
    paired.to_csv(out / "paired.csv")
    counts = paired.outcome.value_counts()
    lines = [
        "# Synthetic fixture only - no model results" if demo else "# Held-out RF classification",
        "", f"Both files cover the same {len(paired)} IDs. See [paired predictions](paired.csv).",
        "", "The agreed instruction is", "", f"> {PROMPT}", "",
        "| Model | Accuracy | Macro F1 | Invalid |", "|---|---:|---:|---:|",
    ]
    for name, row in comparison.iterrows():
        lines.append(f"| {name} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {int(row.invalid)} |")
    lines.extend(["", f"Both versions were correct on {counts.get('both correct', 0)} cases "
                  f"and wrong on {counts.get('both wrong', 0)}. The second version corrected "
                  f"{counts.get('corrected', 0)} errors and introduced {counts.get('regressed', 0)}.",
                  "", "Invalid answers count as errors. Macro F1 averages the three class F1 scores. "
                  "Undefined scores contribute zero. Galleries sample distinct true/predicted pairs."])
    for name, data in frames.items():
        wrong = data[~data.correct & (data.prediction != "INVALID")]
        heading = "Pretrained baseline" if name == "baseline" else "Fine-tuned model"
        lines.extend(["", f"## {heading}", "",
                      f"Wrong class choices total {len(wrong)}. Invalid outputs or label mismatches "
                      f"total {sum(data.prediction == 'INVALID')}.", ""])
        for (actual, predicted), group in wrong.groupby(["label", "prediction"]):
            lines.append(f"- {actual} predicted as {predicted} on {len(group)} of "
                         f"{sum(data.label == actual)} true {actual} cases, including "
                         f"{group.index[0]} at {group.snr_db.iloc[0]} dB.")
        lines.extend(["", f"![Confusion matrix for {name}]({name}/confusion_matrix.png)"])
        for value, kind in [(True, "correct"), (False, "incorrect")]:
            if (data.correct == value).any():
                lines.extend(["", f"![{kind.title()} examples for {name}]({name}/{kind}.png)"])
            else:
                lines.extend(["", f"No {kind} examples in this run."])
    lines.extend(["", "## Interpretation", "",
                  "Review the plotted geometry and raw responses before interpreting errors. "
                  "Generated explanations are unverified model text. The small synthetic dataset "
                  "uses synchronized symbols and Gaussian noise. It cannot establish field performance."])
    (out / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(frames, out, demo):
    prefix = "SYNTHETIC FIXTURE  /  " if demo else "Held-out test  /  "
    rows, snr = [], []
    for name, data in frames.items():
        metrics = save_model(data, out / name, prefix + name)
        rows.append(dict(model=name, **metrics, n=len(data), invalid=sum(data.prediction == "INVALID")))
        for db, group in data.groupby("snr_db"):
            snr.append(dict(model=name, snr_db=db, n=len(group), **scores(group)[0]))
    comparison = pd.DataFrame(rows).set_index("model")
    by_snr = pd.DataFrame(snr)
    comparison.to_csv(out / "comparison.csv")
    by_snr.to_csv(out / "by_snr.csv", index=False)
    save_review(frames, comparison, out, demo)
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    comparison[list(metrics)].T.plot.bar(ax=ax, color=COLORS, rot=0, width=.76)
    ax.set(ylim=(0, 1.24), title=prefix + "model comparison", yticks=np.arange(0, 1.1, .2))
    ax.legend(loc="upper center", ncols=2, frameon=False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)
    fig.savefig(out / "comparison.png", dpi=150)
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for model, color, marker in zip(MODELS, COLORS, ["o", "x"]):
        group = by_snr[by_snr.model == model]
        ax.plot(group.snr_db, group.accuracy, marker=marker, color=color, label=model)
    ax.set(xlabel="SNR (dB)", ylabel="Accuracy", ylim=(-.04, 1.05),
           xticks=sorted(by_snr.snr_db.unique()), title=prefix + "accuracy by SNR")
    ax.legend()
    fig.savefig(out / "by_snr.png", dpi=150)
    print(prefix + "\n" + comparison.to_string())


def evaluate(paths, out, demo=False):
    if out.exists():
        raise FileExistsError(f"Choose a new run directory: {out}")
    truth = ground_truth(demo)
    frames = {model: align(truth, paths[model]) for model in MODELS}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after all tables and plots have been created successfully.
    # A normal sibling folder inherits the project ACL on Windows.
    staging = out.parent / (".pending-" + uuid4().hex)
    staging.mkdir()
    try:
        compare(frames, staging, demo)
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--finetuned", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--run", default="run_01", help="New folder name inside results/runs or results/demo")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", "..") or "\\" in args.run:
        parser.error("Use one folder name for --run")
    if args.demo:
        if args.baseline or args.finetuned:
            parser.error("Demo mode uses only the supplied synthetic fixtures")
        inputs = {m: ROOT / f"tests/fixtures/synthetic_{m}.csv" for m in MODELS}
    else:
        if not args.baseline or not args.finetuned:
            parser.error("Supply --baseline and --finetuned, or --demo")
        inputs = {m: getattr(args, m) for m in MODELS}
        if inputs["baseline"].samefile(inputs["finetuned"]):
            parser.error("Supply separate prediction files")
    destination = ROOT / "results" / ("demo" if args.demo else "runs") / args.run
    evaluate(inputs, destination, args.demo)
    print(destination)
