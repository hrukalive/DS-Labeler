"""RMVPE export compatibility and pitch decoding."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core.paths import RMVPE_MODEL
from engine.f0 import F0Extractor


class F0Tests(unittest.TestCase):
    def test_rvc_mel_padding_and_local_pitch(self):
        extractor = F0Extractor("rmvpe.onnx")
        session = extractor._session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="input", shape=[1, 128, "time"])]
        session.get_outputs.return_value = [SimpleNamespace(name="output", shape=[1, "time", 360])]
        scores = np.zeros((1, 32, 360), np.float32)
        scores[0, 0, [167, 169, 200]] = [0.75, 0.25, 0.6]  # ignore distant peak
        scores[0, 1, 80] = 0.03  # below voicing cutoff
        scores[0, 2, 0] = 1
        scores[0, 3, 359] = 1
        session.run.return_value = [scores]

        f0, uv = extractor.extract(np.zeros(1600, np.float32), 16000)
        names, feed = session.run.call_args.args
        self.assertEqual(names, ["output"])
        self.assertEqual(feed["input"].shape, (1, 128, 32))
        self.assertEqual(feed["input"].dtype, np.float32)
        self.assertAlmostEqual(float(feed["input"][0, 0, 0]), -11.512925, places=5)
        self.assertTrue((feed["input"][:, :, 11:] == 0).all())
        self.assertEqual(f0.shape, (11,))
        self.assertEqual(f0.dtype, np.float32)
        self.assertEqual(uv.dtype, bool)
        self.assertEqual(uv.tolist(), [False, True, False, False] + [True] * 7)
        self.assertTrue((f0[uv] == 0).all())
        self.assertAlmostEqual(float(f0[0]), 219.5, places=2)
        self.assertAlmostEqual(float(f0[2]), 31.7, places=2)
        self.assertAlmostEqual(float(f0[3]), 2005.497, places=2)

    def test_waveform_export_still_receives_audio_and_threshold(self):
        extractor = F0Extractor("rmvpe.onnx")
        session = extractor._session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="waveform"),
                                           SimpleNamespace(name="threshold")]
        session.get_outputs.return_value = [SimpleNamespace(name="f0"), SimpleNamespace(name="uv")]
        session.run.return_value = [np.array([[220., 0.]]), np.array([[False, True]])]
        f0, uv = extractor.extract(np.zeros(160, np.float32), 16000)
        names, feed = session.run.call_args.args
        self.assertEqual(names, ["f0", "uv"])
        self.assertEqual(feed["waveform"].shape, (1, 160))
        self.assertAlmostEqual(float(feed["threshold"]), 0.03)
        self.assertEqual(f0.tolist(), [220., 0.])
        self.assertEqual(uv.tolist(), [False, True])

    @unittest.skipUnless(RMVPE_MODEL.is_file(), "RMVPE weights not installed")
    def test_installed_model_recognizes_tone_and_silence(self):
        extractor = F0Extractor(RMVPE_MODEL, prefer_gpu=False)
        tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(44100) / 44100)
        f0, uv = extractor.extract(tone.astype(np.float32), 44100)
        self.assertGreater((~uv).sum(), 90)
        self.assertAlmostEqual(float(np.median(f0)), 220, delta=2)
        silent, uv = extractor.extract(np.zeros(16000, np.float32), 16000)
        self.assertTrue(uv.all())
        self.assertTrue((silent == 0).all())
