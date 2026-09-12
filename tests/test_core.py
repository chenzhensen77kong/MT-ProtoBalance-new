"""Small synthetic checks; no clinical data, checkpoints or GPU required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CTGDataset
from evaluation_metrics import evaluate_one
from ssl_components import TemporalPrototypeBank
from train_lcu_mean_teacher_protobalance import thresholds_from_labeled_prior, class_balanced_pseudo_loss
from train_lcu_semi_supervised import record_id, split_labeled_records


class CoreChecks(unittest.TestCase):
    def test_record_disjoint_selection(self):
        paths = [Path(f"r{r}_seg{s}.npy") for r in range(10) for s in range(3)]
        labeled, unlabeled = split_labeled_records(paths, 0.20, 200)
        self.assertEqual(len({record_id(p) for p in labeled}), 2)
        self.assertFalse({record_id(p) for p in labeled} & {record_id(p) for p in unlabeled})
        self.assertEqual((labeled, unlabeled), split_labeled_records(paths, 0.20, 200))
        self.assertEqual(record_id(Path("patient_a_12.npy")), "patient_a")

    def test_prior_thresholds(self):
        thresholds = thresholds_from_labeled_prior(torch.tensor([0.8, 0.15, 0.05]), 0.95, 0.10)
        self.assertTrue(torch.allclose(thresholds, torch.tensor([0.95, 0.86875, 0.85625])))

    def test_class_equal_loss_and_gradient(self):
        labels = torch.tensor([[0] * 8 + [1] * 2 + [2]])
        logits = torch.linspace(-1, 1, 33).reshape(1, 3, 11).requires_grad_()
        teacher = F.one_hot(labels, 3).permute(0, 2, 1).float()
        result, coverage, _, counts = class_balanced_pseudo_loss(logits, teacher, torch.tensor([0.95] * 3), 100)
        point_loss = F.cross_entropy(logits, labels, reduction="none")
        expected = torch.stack([point_loss[labels == c].mean() for c in range(3)]).mean()
        self.assertTrue(torch.allclose(result, expected))
        self.assertEqual(counts, [8, 2, 1])
        self.assertEqual(coverage, 1.0)
        result.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_empty_pseudo_mask(self):
        logits = torch.zeros(1, 3, 6, requires_grad=True)
        value, coverage, _, counts = class_balanced_pseudo_loss(logits, torch.full((1, 3, 6), 1/3), torch.tensor([0.95] * 3), 32)
        self.assertEqual(value.item(), 0)
        self.assertEqual(coverage, 0)
        self.assertEqual(counts, [0, 0, 0])
        value.backward()

    def test_prototype_bank(self):
        bank = TemporalPrototypeBank(3, 4, 0.97, 0.2)
        features = torch.tensor([[[1., 1., 0., 0.], [0., 0., 1., 1.], [0., 0., 0., 0.], [0., 0., 0., 0.]]])
        labels = torch.tensor([[0, 0, 1, 1]])
        bank.update_from_labels(features, labels)
        self.assertEqual(bank.initialized.tolist(), [True, True, False])
        self.assertTrue(torch.allclose(bank.prototypes[:2].norm(dim=1), torch.ones(2)))

    def test_bpm_and_legacy_label_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            signal, label = Path(folder) / "signal.npy", Path(folder) / "label.npy"
            np.save(signal, np.full(4800, 150, dtype=np.float32))
            np.save(label, np.full(4800, -1, dtype=np.int64))
            sample = CTGDataset([signal], [label])[0]
            self.assertEqual(tuple(sample["fhrs"].shape), (1, 4800))
            self.assertAlmostEqual(sample["fhrs"].mean().item(), 150/255, places=5)
            self.assertTrue((sample["labels"] == 2).all())

    def test_perfect_global_metrics(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        class Perfect(nn.Module):
            def forward(self, x):
                return F.one_hot(labels, 3).T.float().unsqueeze(0).repeat(x.shape[0], 1, 1) * 10
        loader = DataLoader([{"fhrs": torch.zeros(1, 6), "labels": labels}], batch_size=1)
        result = evaluate_one(Perfect(), loader, torch.device("cpu"), False, 0, 0, 0)
        self.assertEqual(result["macro_dice"], 1)
        self.assertEqual(result["boundary_f1"], 1)
        self.assertEqual(result["confusion_matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])


if __name__ == "__main__":
    unittest.main()
