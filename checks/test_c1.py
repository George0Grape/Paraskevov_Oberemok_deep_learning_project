import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.tinystories_dataset import PretokDataset
from src.models.components.transformer_net import TransformerModel, PositionalEncoding


class LanguageModelChecks(unittest.TestCase):
    def test_causal_mask_blocks_future_tokens(self):
        torch.manual_seed(7)
        model = TransformerModel(31, 8, 2, 16, 2, dropout=0).eval()
        a = torch.tensor([[1], [2], [3], [4], [5]])
        b = a.clone(); b[3:] = torch.tensor([[19], [20]])
        with torch.no_grad():
            x, y = model(a), model(b)
        self.assertEqual(x.shape, (5, 1, 31))
        self.assertTrue(torch.allclose(x[:3], y[:3], atol=1e-6))
        self.assertFalse(torch.allclose(x[3:], y[3:]))

    def test_blocks_have_next_token_targets(self):
        with tempfile.TemporaryDirectory() as d:
            np.arange(17, dtype='<u2').tofile(Path(d) / 'val.bin')
            ds = PretokDataset('val', 4, d)
            self.assertEqual(len(ds), 4)
            x, y = ds[1]
            self.assertEqual(x.tolist(), [4, 5, 6, 7])
            self.assertEqual(y.tolist(), [5, 6, 7, 8])
            del ds

    def test_odd_positional_dimensions(self):
        output = PositionalEncoding(7, dropout=0)(torch.zeros(4, 1, 7))
        self.assertEqual(tuple(output.shape), (4, 1, 7))
        self.assertTrue(torch.isfinite(output).all())

if __name__ == '__main__':
    unittest.main()
