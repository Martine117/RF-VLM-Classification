# RF-VLM-Classification
RF Signal Classification with a Fine-Tuned Vision-Language Model — NLP and LLMs course project.

## Start here

Clone the branch that contains the dataset. All 300 PNGs and both metadata files are included. No download, generation step or ZIP is needed after cloning.

```sh
git clone --branch dataset-evaluation https://github.com/Martine117/RF-VLM-Classification.git
cd RF-VLM-Classification
```

Use your own GitHub access if the repository is private. Create a separate work branch from this checkout before editing. Read the [project requirements](documentation/RF_VLM_Classification.pdf) and [team plan](documentation/RF_VLM_Optimized_Work_Division.pdf).

- **Person 2** can open the [starter notebook](documentation/Person_2_Colab.ipynb) and follow the [Colab instructions](documentation/Person_2_Colab.md). Loading images needs only Python and Pillow.
- **Person 3** can use [sample_029.png](dataset/train/sample_029.png) to test the upload interface. Connect Person 2’s inference function to the saved adapter for the live demonstration.
- **Person 1** can [install and check](#install-and-check) the evaluation environment and [score the two files](#receive-and-score-predictions) when available.

## Dataset and evaluation

Use [the Colab handoff](documentation/Person_2_Colab.md) for ready-to-run loading and prediction export cells. The images are already generated. Open the [class and noise comparison](examples/constellations.png) for a visual introduction. The annotated sheet uses training images only and is outside the dataset.

The experiment compares a pretrained VLM with its fine-tuned version on the same IQ constellation task. Person 1 supplies the frozen data and evaluation pipeline. Person 2 handles inference and training. Person 3 integrates the model with the app. **Real model results are pending.**

The [rubric checklist and audit](documentation/Verification.md) separate completed preparation from the evidence still needed for submission. The professor's brief allows approximately 300–500 examples. The team chose 300 and a 70/15/15 split.

### Data contract

| Modulation | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| BPSK | 70 | 15 | 15 | 100 |
| QPSK | 70 | 15 | 15 | 100 |
| 16-QAM | 70 | 15 | 15 | 100 |
| **Total** | **210** | **45** | **45** | **300** |

- `dataset/{train,validation,test}/sample_NNN.png` contains 384 × 384 RGB images. Use only the listed paths. Keep the frozen splits.
- `metadata/metadata.csv` is the scoring key. `sample_id` joins predictions, `image_path` is relative to this root, `label` is the true class, `split` fixes usage, `signal_id` identifies the original sequence and `snr_db` is the nominal symbol SNR.
- `metadata/dataset_manifest.jsonl` has one JSON object per image with ID, path, split, instruction and **training-only** target. Send just the RGB image and the fixed instruction to the VLM. Put the training target in the assistant turn. IDs and paths stay in the loader. Keep label and SNR lookup outside inference.
- `scripts/` holds the generator, validator and paired evaluator. `tests/fixtures/` contains artificial answers on nine training IDs. `examples/` and `documentation/` are for people. `predictions/` contains the blank template. `results/` holds validation and separate evaluation runs.

Each image draws 256 equiprobable symbols with replacement, enough for 16 observations per 16-QAM point on average. BPSK uses ±1, QPSK uses both components ±1/√2, and 16-QAM uses both components from {±1, ±3}/√10. Expected energy is one in each case. Independent complex AWGN uses variance `10**(-snr_db/10)/2` per real component. The 6, 9, 12, 15 and 18 dB settings approximately halve noise power at each step. Each class and SNR pair contributes 14/3/3 images. This controls for class and noise differences across splits.

Seed `20261226` shuffles assignments before naming and derives separate symbol and noise streams by source index. Each original sequence yields one image. The common plot uses limits ±2.5, no axes or text and identical blue dots on white. Keep the full square image when resizing. Synthetic IQ at synchronized symbol times omits hardware impairments, fading, time order and unseen classes. Results will describe this simulation only.

### Install and check

From this project root use Python 3.13 (tested on 3.13.7) and a separate virtual environment. In PowerShell run the following. On Linux or macOS activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
```

If activation is restricted, run `.\.venv\Scripts\python.exe` in place of `python` after creating the environment. Validation reads all PNGs and rewrites [the audit](results/validation.json) and training sheet. Tests cover reproduction, noise scaling, scoring arithmetic, coverage and invalid responses. For independent regeneration use a new directory each time.

```text
python scripts/generate_dataset.py --root .work/rebuilt
python scripts/validate_dataset.py --root .work/rebuilt
```

The generator refuses to overwrite existing images or tables. Without `--root` it builds in the project root when those outputs are absent. Compare `sorted_rgb_sha256` with the shipped audit. Use the pinned plotting stack for pixel replay because renderer differences can change edge pixels. The [verification notes](documentation/Verification.md) record measured checks.

### Access and Colab

Opening the notebook in Colab does not copy the dataset into its runtime. Follow the first cell to clone the branch there. Keep the supplied split. Select checkpoints on validation only. Use identical processing, decoding and this fixed prompt for both test passes.

> Which modulation is shown in this IQ constellation? Reply with exactly one label: BPSK, QPSK, or 16-QAM.

Freeze the prompt and inference settings before the zero-shot pass. Save those responses before adapting the same model. Keep them sealed through training and validation. Run the second test pass only with the final adapter. Ask Person 2 for both files and the [run details](documentation/Person_2_Colab.md) to verify the comparison.

For the main demonstration, give Person 3 [this unannotated training PNG](dataset/train/sample_029.png). Use the working app to upload it, run the fine-tuned model and show its actual response, including any explanation. Never substitute a known answer or pass the annotated sheet to the model. The demo is separate from the held-out results.

### Receive and score predictions

Use two copies of [the blank template](predictions/prediction_template.csv). Save UTF-8 CSV with this exact header and one row per test ID. Example syntax below uses fictional IDs.

```csv
sample_id,predicted_label,raw_response
sample_XXX,QPSK,QPSK
sample_YYY,INVALID,"Maybe BPSK, maybe QPSK"
```

Keep the original decoded assistant text without echoed prompt or control tokens. Use a CSV writer for commas and line breaks. Trim surrounding whitespace and uppercase to derive the predicted label. Use `INVALID` for anything outside BPSK, QPSK and 16-QAM, including empty responses. Leave the raw field empty for an empty generation.

The evaluator rejects malformed files, wholly blank templates, repeated IDs, missing IDs and non-test IDs. Row order is irrelevant. Invalid labels, invalid text or disagreement between the two fields count as errors. Every submitted test case contributes to accuracy. An invalid output is a false negative for its true class. The fourth prediction column records these responses separately. Macro scores average only the three real classes with undefined ratios set to zero.

Run the synthetic check independently with `python scripts/evaluate_models.py --demo --run demo_01`. Its outputs go to `results/demo/demo_01/`. Never cite fixture scores as model results.

After receiving both files, place `baseline.csv` and `finetuned.csv` in `predictions/` and run these commands.

```text
python scripts/validate_dataset.py
python scripts/evaluate_models.py --baseline predictions/baseline.csv --finetuned predictions/finetuned.csv --run final_01
```

Use a new run name for every attempt. Start with `results/runs/final_01/evaluation.md` for accuracy, macro F1, both confusion matrices, paired changes, class confusions and example galleries. `paired.csv` matches the two decisions by ID. Review `comparison.csv` and `by_snr.csv` and their charts. Each model folder contains a classification report, per-class CSV, matrix CSV and PNG, raw responses and reasons in JSONL, and complete correct/incorrect lists. The galleries show up to six examples per outcome, prioritizing different true/predicted pairs.

Before updating the report, check a few correct and incorrect examples against the plots and raw responses. Discuss observed errors, invalid text, limitations and any regressions. If a category is empty, say so. Generated explanations are unverified model output. One test decision changes accuracy by 2.22 percentage points and a single SNR decision by 11.11 points.

Local prediction files, runs, environments and distribution ZIPs are excluded from Git. Review any real outputs before sharing them. See the [editable report](documentation/Person_1_Report.md) and [report PDF](documentation/Person_1_Report.pdf).

### Optional offline handoff

Run `python scripts/package_delivery.py` to validate and export the project and dataset ZIPs to `../RF-VLM-Exports/`. To repeat, use `--output` with a new directory outside the checkout. The packager checks every archived file against its source. The full project includes the report, requirements, team plan, evaluation pipeline and tests. For the final submission, separately include the reviewed real predictions and run outputs along with the updated report.
