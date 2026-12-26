"""Run from the repository root with python -m unittest discover -s tests -v."""
import csv
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_models as ev
import generate_dataset as gen
import validate_dataset as qa


class DatasetTests(unittest.TestCase):
    def test_frozen_files_and_noise(self):
        rows, report = qa.validate(gen.ROOT)
        self.assertEqual(len(rows), 300)
        self.assertEqual(report["points_outside_axes"], 0)
        self.assertEqual(report["splits"], {"train": 210, "validation": 45, "test": 45})

    def test_seed_and_expected_sigma(self):
        row = next(gen.plan())
        clean, noise = gen.simulate(row)
        again, same = gen.simulate(row)
        np.testing.assert_array_equal(clean, again)
        np.testing.assert_array_equal(noise, same)
        # Raising the target by 10 dB divides noise power by ten, with symbols unchanged.
        other, quieter = gen.simulate(dict(row, snr_db=row["snr_db"]+10))
        np.testing.assert_array_equal(clean, other)
        np.testing.assert_allclose(noise, quieter*np.sqrt(10))

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            gen.generate(gen.ROOT)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.truth = ev.ground_truth()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.rows = [[sid, label, label] for sid, label in self.truth.label.items()]

    def write(self, rows, name="file.csv", header=ev.FIELDS):
        path = self.folder / name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_coverage_and_format_errors(self):
        r = self.rows
        for values, msg in [(r[:-1], "missing"), (r+[r[0]], "duplicates"),
                            (r+[["sample_001", "BPSK", "BPSK"]], "unexpected"),
                            (r+[["bad", "row"]], "malformed")]:
            with self.subTest(msg), self.assertRaisesRegex(ValueError, msg):
                ev.align(self.truth, self.write(values))
        with self.assertRaisesRegex(ValueError, "header"):
            ev.align(self.truth, self.write(r, header=["wrong"]))
        with self.assertRaisesRegex(ValueError, "blank template"):
            ev.align(self.truth, gen.ROOT / "predictions/prediction_template.csv")

    def test_invalid_outputs_are_errors(self):
        for row, values in zip(self.rows, [("", ""), ("QPSK", "BPSK"), ("OTHER", "QPSK"),
                                           ("BPSK", "BPSK or QPSK"), ("INVALID", "")]):
            row[1:] = values
        self.rows[5][2] = "  " + self.rows[5][1].lower() + "\n"
        df = ev.align(self.truth, self.write(self.rows[::-1]))
        self.assertEqual(df.prediction.tolist().count("INVALID"), 5)
        self.assertEqual(ev.matrix(df)["INVALID"].sum(), 5)
        self.assertAlmostEqual(ev.scores(df)[0]["accuracy"], 40/45)

    def test_fixture_arithmetic(self):
        truth = ev.ground_truth(demo=True)
        self.assertTrue(set(truth.index).isdisjoint(self.truth.index))
        df = ev.align(truth, gen.ROOT / "tests/fixtures/synthetic_baseline.csv")
        overall, report = ev.scores(df)
        self.assertEqual(ev.matrix(df).values.tolist(), [[2,1,0,0],[0,2,1,0],[0,1,1,1]])
        self.assertAlmostEqual(overall["accuracy"], 5/9)
        self.assertAlmostEqual(overall["macro_f1"], (.8 + 4/7 + .4)/3)
        self.assertEqual(report["QPSK"]["precision"], .5)

    def test_all_invalid(self):
        data = ev.align(self.truth, self.write([[i, "INVALID", ""] for i in self.truth.index]))
        self.assertEqual(sum(ev.scores(data)[0].values()), 0)
        self.assertEqual(ev.matrix(data)["INVALID"].sum(), 45)

    def test_full_pipeline_on_temporary_synthetic_inputs(self):
        out = self.folder / "synthetic_only"
        paths = {"baseline": self.write(self.rows[::-1], "a.csv"),
                 "finetuned": self.write(self.rows[1:])}
        with self.assertRaisesRegex(ValueError, "missing"):
            ev.evaluate(paths, out)
        self.assertFalse(out.exists())
        self.rows[0][1:] = ["INVALID", "I cannot tell"]
        self.write(self.rows)
        # Keep artificial test scores out of experiment logs.
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate(paths, out)
        self.assertEqual(pd.read_csv(out/"comparison.csv").invalid.tolist(), [0, 1])
        self.assertEqual(pd.read_csv(out/"by_snr.csv").n.tolist(), [9]*10)
        self.assertEqual(pd.read_csv(out/"finetuned/incorrect.csv").sample_id.tolist(), [self.rows[0][0]])
        self.assertTrue(pd.read_csv(out/"baseline/incorrect.csv").empty)
        self.assertEqual(len(list(out.rglob("*.png"))), 8)
        for p in out.rglob("*.png"):
            with Image.open(p) as im:
                im.verify()
        with self.assertRaises(FileExistsError):
            ev.evaluate(paths, out)
