"""Standalone Step 8 routing; no borrower data or model dependencies required."""
from pathlib import Path
from unittest import TestCase, mock

from src import step08_train_champion_v3 as step


class OutputIsolation(TestCase):
    def test_train_default_does_not_overlap_frozen_evidence(self):
        with mock.patch("sys.argv", ["step08", "--mode", "train"]), \
                mock.patch.object(step, "run_train_mode") as train:
            step.main()
        self.assertEqual(train.call_args.args[2], step.PROJECT_ROOT / "outputs/retrain/latest")

    def test_evidence_default_is_unchanged(self):
        with mock.patch("sys.argv", ["step08"]), \
                mock.patch.object(step, "export_evidence_outputs") as export:
            step.main()
        export.assert_called_once_with(step.OUTPUT_FINAL)

    def test_retrain_rejects_published_paths_before_loading_data(self):
        with mock.patch.object(step, "require_train_dependencies") as deps:
            for path in (step.OUTPUT_FINAL, step.OUTPUT_FINAL / "nested",
                         step.OUTPUT_FINAL.parent / "retrain/../final"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside"):
                    step.run_train_mode(Path("missing-train.gz"), Path("missing-test.gz"), path)
            deps.assert_not_called()
