import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import factorized_linear


class ResearchPrimitiveTests(unittest.TestCase):
    def test_factorization_and_bias(self):
            left = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
            right = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
            bias = torch.tensor([1., 0., -1.])
            x = torch.tensor([[1., 2., 3., 4.]])
            output = factorized_linear(left, right, bias)(x)
            self.assertTrue(torch.allclose(output, x @ right.T @ left.T + bias))
            with self.assertRaises(ValueError):
                factorized_linear(left, right[:1], bias)


if __name__ == "__main__":
    unittest.main()
