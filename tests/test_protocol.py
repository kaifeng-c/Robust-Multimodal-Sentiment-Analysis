"""Small tests without dataset downloads, model checkpoints or a GPU."""
import unittest

import numpy as np

from alignment.match import align_sequences
from inject import UNK_ID, inject, sample_slots


class MaskingTest(unittest.TestCase):
    def setUp(self):
        ids = [101, 21, 22, 23, 24, 25, 26, 102, 0, 0]
        self.split = {
            "text_bert": np.array([[ids, [1]*8 + [0]*2, [0]*10]]),
            "audio": np.ones((1, 10, 5)),
            "vision": np.ones((1, 10, 20)),
        }

    def test_endpoints(self):
        self.assertEqual(len(sample_slots(self.split, 0, 46)[0]), 0)
        self.assertEqual(sorted(sample_slots(self.split, 1, 46)[0]), list(range(1, 7)))
        self.assertEqual(len(sample_slots(self.split, 0.9, 46)[0]), 3)

    def test_modalities_share_positions_without_modifying_source(self):
        out = inject(self.split, ["text", "vision", "audio"], 0.5, 1,
                     encode_text_fn=lambda tb: tb[:, 0, :, None])
        mask = out["text"][0, :, 0] == UNK_ID
        self.assertEqual(mask.sum(), 3)
        for mod in ["audio", "vision"]:
            np.testing.assert_array_equal(mask, (out[mod][0] == 0).all(axis=1))
            self.assertTrue(self.split[mod].all())
        np.testing.assert_array_equal(self.split["text_bert"][:, 1:], out["text_bert"][:, 1:])
        self.assertFalse((self.split["text_bert"][:, 0] == UNK_ID).any())

    def test_alignment_gaps(self):
        pairs, missing, extra = align_sequences(["good", "very", "clear"], ["good", "clear"])
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 0), (2, 1)])
        self.assertEqual(missing, {1})
        self.assertFalse(extra)


if __name__ == "__main__":
    unittest.main()
