"""Check fail-closed holdout behavior and pairing without touching test data."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.analyze_final_evaluation import bootstrap, matched_predictions
from src.training.final_protocol import claim_holdout
from src.training.sanity import ROOT


class FinalProtocolTests(unittest.TestCase):
    def test_cli_requires_final_test_flag(self):
        with TemporaryDirectory() as directory:
            config = Path(directory)/"config.yaml"
            config.write_text("stage: M6\nfold: null\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT/"scripts/evaluate.py"), "--config", str(config),
                 "--checkpoint", str(Path(directory)/"unused.pt"), "--split", "test"],
                capture_output=True, text=True, cwd=ROOT, check=False,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Test evaluation requires both --final-test and stage: M6", result.stderr)

    def test_exclusive_claim(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)/"checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            receipt = Path(directory)/"receipts"/"model.json"
            claim_holdout(receipt, "model", checkpoint)
            with self.assertRaises(FileExistsError):
                claim_holdout(receipt, "model", checkpoint)

    def test_paired_sequences_reject_different_labels(self):
        row = dict(sample_id="s", signer_id="a", true_class="1", predicted_class="1")
        rows = {("e1", 0):[row], ("e0", 0):[dict(row, true_class="2")]}
        with self.assertRaises(ValueError):
            matched_predictions(rows)

    def test_bootstrap_at_zero_and_positive_delta(self):
        draws = np.array([[0, 1], [1, 1], [0, 0]])
        self.assertEqual(bootstrap(np.zeros(2), draws)["conclusion"], "未见可靠差异")
        self.assertEqual(bootstrap(np.ones(2), draws)["lower"], 1)
