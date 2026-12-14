"""Disk spectrum cache invalidation and atomic replacement."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core.recording import read_spectrum_cache, save_spectrum_cache
from core.spectrogram import spec_from_audio


class SpectrumCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "spectrum" / "clip.npz"
        self.options = dict(hop=80, window="hann", max_freq=15000, mel_res=5,
                            scale="linear", db_min=-10, db_max=55)
        tone = np.sin(2 * np.pi * 220 * np.arange(4000) / 16000)
        self.spec = spec_from_audio(tone, 16000, **self.options)
        save_spectrum_cache(self.path, "wav1", self.spec, self.options)

    def read(self, version="wav1", sr=16000, count=4000, **changes):
        return read_spectrum_cache(self.path, version, sr, count, self.options | changes)

    def test_pixels_and_projection_match_until_recording_or_settings_change(self):
        cached = self.read()
        self.assertTrue(np.array_equal(cached.data, self.spec.data))
        for field in ("fps", "sr", "hop", "n_rows", "fmax", "n_fft", "window", "scale"):
            self.assertEqual(getattr(cached, field), getattr(self.spec, field))
        self.assertIsNone(self.read(version="wav2"))
        self.assertIsNone(self.read(sr=44100))
        self.assertIsNone(self.read(count=4200))
        for key, value in dict(hop=55, window="hamming", max_freq=16000, mel_res=6,
                               scale="mel", db_min=-5, db_max=60).items():
            with self.subTest(key=key):
                self.assertIsNone(self.read(**{key: value}))

    def test_corrupt_truncated_or_wrong_shape_is_a_miss(self):
        with np.load(self.path, allow_pickle=False) as raw:
            key, data = raw["key"], raw["data"]
        for bad in (data[:, :-1], data[:-1], data.astype(np.float32)):
            np.savez(self.path, key=key, data=bad)
            self.assertIsNone(self.read())
        np.savez(self.path, key="old format", data=data)
        self.assertIsNone(self.read())
        self.path.write_bytes(self.path.read_bytes()[:-20])
        self.assertIsNone(self.read())
        self.path.write_bytes(b"corrupt")
        self.assertIsNone(self.read())

    def test_write_failure_keeps_previous_file_and_propagates(self):
        with patch.object(Path, "replace", side_effect=PermissionError("read-only")):
            with self.assertRaises(PermissionError):
                save_spectrum_cache(self.path, "wav2", self.spec, self.options)
        self.assertIsNotNone(self.read())
        self.assertFalse(list(self.path.parent.glob("*.tmp")))
