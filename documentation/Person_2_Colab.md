# Person 2 • Load the RF dataset in Colab

The handoff contains all 300 RGB images. Keep the supplied split. You can start with Python, Pillow and the standard library. Leave your model environment intact. The pinned requirements are for exact regeneration and auditing in a separate environment.

## 1. Open the dataset

Upload `RF_VLM_Person2_Dataset.zip` in Colab's Files panel. Run this cell once per new runtime, from the directory containing the archive.

```python
from pathlib import Path
from zipfile import ZipFile

with ZipFile("RF_VLM_Person2_Dataset.zip") as z:
    assert z.testzip() is None
    z.extractall(".")
root = Path("RF_VLM_Person2_Dataset")
```

Alternatively, after the branch has been published, clone the shared repository in a fresh runtime with `!git clone --branch dataset-evaluation --single-branch https://github.com/Martine117/RF-VLM-Classification.git`. Use your usual authenticated Git access for a private repository. Skip the extraction cell and set `from pathlib import Path` and `root = Path("RF-VLM-Classification")`. Never paste a token in a shared notebook.

## 2. Read only what the model needs

```python
import csv
import json
from PIL import Image

with (root / "metadata/dataset_manifest.jsonl").open(encoding="utf-8") as f:
    items = [json.loads(line) for line in f]
train, val, test = ([x for x in items if x["split"] == s]
                    for s in ("train", "validation", "test"))
assert (len(train), len(val), len(test)) == (210, 45, 45)
assert all("target" not in x for x in val + test)

def inputs(x):
    with Image.open(root / x["image_path"]) as im:
        return im.convert("RGB"), x["instruction"]

def training_example(x):
    assert x["split"] == "train"
    image, prompt = inputs(x)
    return {"image": image, "instruction": prompt, "answer": x["target"]}

example = training_example(train[0])
display(example["image"])
print(example["instruction"], "Training target =", example["answer"])
```

Use your VLM's processor and chat template. Put the image and instruction in the user turn. Use the answer only as the supervised assistant target. Mask prompt tokens in the training loss as appropriate for your model. Keep the whole square image. Avoid crops, rotations and overlays. Shuffle only the training rows with a recorded seed.

For model selection, score generated validation answers against a **separate** lookup after inference. Never pass this lookup, IDs, file paths, split names, SNR or the CSV to the model.

```python
with (root / "metadata/metadata.csv").open(encoding="utf-8", newline="") as f:
    val_truth = {r["sample_id"]: r["label"] for r in csv.DictReader(f)
                 if r["split"] == "validation"}
assert len(val_truth) == 45
```

## 3. Save both prediction files

Use one pretrained VLM for both runs. Freeze the manifest instruction, processor and decoding settings before the first test pass. Debug on training or validation images.

1. Save the zero-shot responses on the 45 test images before adaptation. Use no in-context examples. Keep these responses sealed during development.
2. Adapt the same VLM with LoRA or QLoRA where supported. Use only the 210 training examples for fitting and the 45 validation examples for model selection. Save the adapter, training notebook and reusable inference code.
3. Freeze the selected adapter. Run it on exactly the same 45 test images under the same inference settings. Only then compare the two sets of responses. Never choose prompts, hyperparameters or checkpoints from test performance.

Send the base model name and revision, processor, adapter settings, training seed, learning rate, batch size, epochs, validation selection rule, decoding parameters, GPU and compute limitations with the prediction files. Person 1 can verify the IDs from the CSVs. The run notes are needed to verify how the predictions were obtained.

```python
def export_predictions(predict, filename):
    # predict(image, prompt) returns just the decoded new assistant text.
    # Exclude template/control tokens and the echoed prompt. Keep all other text.
    with open(filename, "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "predicted_label", "raw_response"])
        for x in test:
            raw = predict(*inputs(x))
            label = raw.strip().upper()
            if label not in ("BPSK", "QPSK", "16-QAM"):
                label = "INVALID"
            writer.writerow([x["sample_id"], label, raw])

# Run at the corresponding stages after defining your inference functions.
# export_predictions(base_predict, "baseline.csv")
# export_predictions(adapter_predict, "finetuned.csv")
```

Download both CSV files from Colab before the runtime ends. Send both to Person 1 with your settings. `predictions/prediction_template.csv` contains the exact IDs. Keep one row per ID even for a refusal or empty generation. Use `INVALID` for these and keep the original response. Resolve infrastructure failures before submitting a complete run. Never repair a response using ground truth.

The fixed scoring rule requires one exact label after trimming and case normalization. Keep any extra explanation intact in `raw_response` even though it fails this rule. Display the actual response in the app. Treat generated explanations as unverified text.

For the live app demo, give Person 3 `dataset/train/sample_029.png`. It is a cleanly visible training example. Never pass the filename, its label or the annotated comparison sheet to the VLM. Demonstrate the saved adapter through the working app and keep the demo separate from held-out results.

## 4. Optional audit or reproduction

From the extracted folder in a separate Python 3.13 environment, install with `python -m pip install -r requirements.txt`. Run `python scripts/validate_dataset.py` to verify every file. See `results/validation.json`. To regenerate independently run `python scripts/generate_dataset.py --root reproduction` then `python scripts/validate_dataset.py --root reproduction`. Use a fresh destination each time. The annotated comparison and evaluation code are outside the model inputs.

Each image represents 256 independent symbols in a synthetic, synchronized AWGN channel. SNR is defined against unit mean constellation power. At each of 6, 9, 12, 15 and 18 dB each class contributes 14 train, 3 validation and 3 test samples. Results apply only to this simulation.
