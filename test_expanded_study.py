import unittest
from types import SimpleNamespace

import torch

from expanded_study import random_factors, score_windows


class ToyModel(torch.nn.Module):
    def forward(self, input_ids):
        logits = torch.zeros((*input_ids.shape, 4))
        return SimpleNamespace(logits=logits)


class ExpandedStudyTests(unittest.TestCase):
    def test_scoring_independent_blocks(self):
        windows = score_windows(ToyModel(), torch.tensor([0, 1, 2, 3] * 4), 4, 8)
        self.assertEqual([w["start_token"] for w in windows], [0, 8])
        self.assertEqual([w["scored_tokens"] for w in windows], [6, 6])
        for row in windows:
            self.assertAlmostEqual(row["nll"], torch.log(torch.tensor(4.)).item(), places=6)

    def test_rejects_partial_or_invalid_windows(self):
        for tokens, context, window in [(torch.zeros(9, dtype=torch.long), 4, 8),
                                        (torch.zeros(8, dtype=torch.long), 3, 8),
                                        (torch.zeros(8, dtype=torch.long), 1, 8),
                                        (torch.zeros(0, dtype=torch.long), 4, 8)]:
            with self.assertRaises(ValueError):
                score_windows(ToyModel(), tokens, context, window)

    def test_random_projection_reproducibility_and_error(self):
        weight = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        left, right = random_factors(weight, 2, 2026)
        left_again, right_again = random_factors(weight, 2, 2026)
        other, _ = random_factors(weight, 2, 2027)
        self.assertTrue(torch.equal(left, left_again))
        self.assertTrue(torch.equal(right, right_again))
        self.assertFalse(torch.allclose(left, other))
        self.assertTrue(torch.allclose(left.T @ left, torch.eye(2), atol=1e-6))
        self.assertTrue(torch.allclose(right, left.T @ weight))


if __name__ == "__main__":
    unittest.main()
