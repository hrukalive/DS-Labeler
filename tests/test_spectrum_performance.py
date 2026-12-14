"""Display STFT must limit intermediate arrays without changing pixels."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core.spectrogram import spec_from_audio


class SpectrumPerformanceTests(unittest.TestCase):
    def test_pixels_match_whole_sentence_reference_including_tail(self):
        # Digests from the previous full-matrix implementation, including both defaults.
        i = np.arange(9731)
        samples = (((i * 31 % 103) * i % 59 - 29) / 64).astype(np.float32)
        for options, expected in (
            ({}, "a6571d9f1bc5ddb4aa8531b25456a92d08bd75c26f07df7b37ae266287bbf65b"),
            (dict(hop=55, max_freq=15000, mel_res=5, db_min=-10),
             "9633208667ccdd86953bfa7fecbb064fe11d37500a04931d97e12397adfc3a2b"),
            (dict(scale="linear", window="hann", hop=101),
             "0f59a48932fa9a6c34a07040b8f7df0eab812afcc056e983ebc8fb289193baea"),
            (dict(scale="log", window="flattop", hop=63, n_fft=511),
             "a3f60572746cb483bd0a653fae5a4be90eeffab4c823072f28ebe1ed155db759"),
        ):
            with self.subTest(options=options):
                spec = spec_from_audio(samples, 44100, **options)
                self.assertEqual(sha256(spec.data.tobytes()).hexdigest(), expected)

    def test_decibels_are_computed_in_bounded_blocks(self):
        sizes = []
        log10 = np.log10

        def record(block):
            sizes.append(block.size)
            return log10(block)

        with patch.object(np, "log10", record):
            spec = spec_from_audio(np.zeros(44100), 44100, hop=55)
        self.assertLessEqual(max(sizes), 32 * (spec.n_fft // 2 + 1))
