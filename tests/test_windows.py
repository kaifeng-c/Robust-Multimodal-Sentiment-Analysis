import unittest

import numpy as np

from alignment.match import token_windows


class WindowTest(unittest.TestCase):
    def test_shared_wordpiece_window_and_missing_word(self):
        offsets = np.array([[0, 0], [0, 4], [4, 7], [8, 11], [0, 0]])
        words = [dict(word="playing", start=0.2, end=0.7)]
        spans = token_windows("Playing now", offsets, words)
        np.testing.assert_allclose(spans[1:3], [[0.2, 0.7]] * 2)
        self.assertTrue((spans[[0, 3, 4]] == -1).all())

    def test_no_speech(self):
        spans = token_windows("hello", np.array([[0, 5]]), [])
        self.assertTrue((spans == -1).all())
