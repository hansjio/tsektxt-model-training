"""eval_metrics.metrics_from: hand-checked values (not credible = label 0 is the positive class)."""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_metrics import metrics_from


class Metrics(unittest.TestCase):
    def test_hand_computed(self):
        # y_true 0 0 0 1 1 / y_pred 0 0 1 1 0, pos = 0: tp=2 fp=1 fn=1 tn=1
        m = metrics_from([0, 0, 0, 1, 1], [0, 0, 1, 1, 0], 0)
        self.assertAlmostEqual(m["accuracy"], 0.6)
        self.assertAlmostEqual(m["precision_not_credible"], 2 / 3)
        self.assertAlmostEqual(m["recall_not_credible"], 2 / 3)
        self.assertAlmostEqual(m["f1_not_credible"], 2 / 3)
        self.assertEqual(m["confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible"], [[1, 1], [1, 2]])
        self.assertEqual(m["n"], 5)

    def test_same_function_everywhere(self):
        import baseline  # train.py needs `datasets`; it imports the same name from eval_metrics
        self.assertIs(baseline.metrics_from, metrics_from)
        src = (Path(__file__).resolve().parents[1] / "src")
        for f in ("train.py", "evaluate_external.py", "baseline.py"):
            text = (src / f).read_text(encoding="utf-8")
            self.assertIn("from eval_metrics import metrics_from", text, f)
            self.assertNotIn("def metrics_from", text, f)


if __name__ == "__main__":
    unittest.main()
