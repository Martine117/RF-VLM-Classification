"""Package only the reviewed dataset and Person 1 deliverables. Never collect private runs."""
from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from generate_dataset import ROOT
from validate_dataset import validate


def package(name, mapping, output):
    """Map archive-relative paths to project paths, then verify every archived byte."""
    target = output / f"{name}.zip"
    members = {f"{name}/{key}": ROOT / source for key, source in mapping.items()}
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for member, source in sorted(members.items()):
            archive.write(source, member)
    with ZipFile(target) as archive:
        if archive.testzip() is not None or sorted(archive.namelist()) != sorted(members):
            raise ValueError(f"Archive integrity check failed for {target}")
        for member, source in members.items():
            if archive.read(member) != source.read_bytes():
                raise ValueError(f"Archive mismatch for {member}")
    print(f"Verified {target} ({len(members)} files, {target.stat().st_size:,} bytes)")


def build(output):
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Choose an archive directory outside the repository with --output")
    rows, summary = validate(ROOT)
    saved = json.loads((ROOT / "results/validation.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(summary)):
        raise ValueError("Refresh the audit with scripts/validate_dataset.py first")
    common = [r["image_path"] for r in rows] + [
        "metadata/metadata.csv", "metadata/dataset_manifest.jsonl", "requirements.txt",
        "scripts/generate_dataset.py", "scripts/validate_dataset.py",
        "predictions/prediction_template.csv", "results/validation.json",
    ]
    full = common + [
        "README.md", ".gitignore", ".gitattributes",
        "scripts/evaluate_models.py", "scripts/package_delivery.py",
        "examples/constellations.png", "tests/test_pipeline.py",
        "tests/fixtures/synthetic_baseline.csv", "tests/fixtures/synthetic_finetuned.csv",
        "documentation/Person_1_Report.md", "documentation/Person_1_Report.pdf",
        "documentation/RF_VLM_Classification.pdf",
        "documentation/RF_VLM_Optimized_Work_Division.pdf",
        "documentation/Person_2_Colab.md", "documentation/Person_2_Colab.ipynb",
        "documentation/Verification.md",
    ]
    for file in full:
        if not (ROOT / file).is_file():
            raise FileNotFoundError(file)
    output.mkdir(parents=True, exist_ok=True)
    for name in ["RF_VLM_Person1", "RF_VLM_Person2_Dataset"]:
        if (output / f"{name}.zip").exists():
            raise FileExistsError("Use --output with a fresh directory")
    package("RF_VLM_Person1", {f: f for f in full}, output)
    handoff = {f: f for f in common}
    handoff["README.md"] = "documentation/Person_2_Colab.md"
    handoff["Person_2_Colab.ipynb"] = "documentation/Person_2_Colab.ipynb"
    package("RF_VLM_Person2_Dataset", handoff, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "RF-VLM-Exports",
                        help="Destination outside the repository (default: ../RF-VLM-Exports)")
    build(parser.parse_args().output)
