"""Regression coverage for inference resource and output contracts."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

import infer


class FixedPrediction(torch.nn.Module):
    """Return a fixed map independently of the input pixels."""

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        """Return the deterministic saliency map on the input device."""
        return torch.arange(8, device=clip.device).reshape(1, 1, 2, 4) / 7


class InferenceContractTests(unittest.TestCase):
    """Exercise observable behavior through existing inference functions."""

    def test_video_returns_last_rgb_frames_and_releases_capture(self) -> None:
        """Keep the last requested frames and convert BGR to RGB."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "rgb.mp4"
            source.touch()
            capture = Mock()
            capture.isOpened.return_value = True
            frames = [
                np.full((2, 3, 3), (value, value + 1, value + 2), np.uint8)
                for value in (10, 20, 30)
            ]
            capture.read.side_effect = [
                *((True, frame) for frame in frames),
                (False, None),
            ]
            with patch.object(infer.cv2, "VideoCapture", return_value=capture):
                actual, stem = infer.read_rgb_clip(source, 2)
            self.assertIsInstance(actual, list)
            self.assertEqual(stem, "rgb")
            self.assertEqual(len(actual), 2)
            for result, expected in zip(actual, frames[-2:]):
                torch.testing.assert_close(
                    result,
                    torch.from_numpy(expected[..., ::-1].copy()).permute(
                        2, 0, 1
                    ),
                    rtol=0,
                    atol=0,
                )
            capture.release.assert_called_once_with()

    def test_capture_released_when_reading_raises(self) -> None:
        """Preserve the original exception and release the opened capture."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "rgb.mp4"
            source.touch()
            for reader in (
                lambda: infer.read_rgb_clip(source, 1),
                lambda: infer.read_video_last_frame(source),
            ):
                with self.subTest(reader=reader):
                    capture = Mock()
                    capture.isOpened.return_value = True
                    failure = RuntimeError("decoder failed")
                    capture.read.side_effect = failure
                    with patch.object(
                        infer.cv2, "VideoCapture", return_value=capture
                    ):
                        with self.assertRaises(RuntimeError) as raised:
                            reader()
                    self.assertIs(raised.exception, failure)
                    capture.release.assert_called_once_with()

    def test_unopened_capture_keeps_error_message(self) -> None:
        """Release a failed capture without attempting to read frames."""
        capture = Mock()
        capture.isOpened.return_value = False
        with patch.object(infer.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(
                ValueError, "Could not open ground-truth video: absent.mp4"
            ):
                infer.read_video_last_frame(Path("absent.mp4"))
        capture.read.assert_not_called()
        capture.release.assert_called_once_with()

    def test_empty_video_keeps_error_and_releases_capture(self) -> None:
        """Reject an opened video without readable frames."""
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)
        with patch.object(infer.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(
                ValueError,
                "Ground-truth video contains no readable frames: empty.mp4",
            ):
                infer.read_video_last_frame(Path("empty.mp4"))
        capture.release.assert_called_once_with()

    def test_export_without_ground_truth_preserves_files_and_dtypes(
        self,
    ) -> None:
        """Export float32 maps and still finish when no target is available."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "frames"
            inputs.mkdir()
            Image.fromarray(np.full((2, 4, 3), 80, np.uint8)).save(
                inputs / "000001.png"
            )
            output = root / "output"
            args = Namespace(
                checkpoint="best.pt",
                image=None,
                clip=str(inputs),
                ground_truth=None,
                out_dir=str(output),
            )
            loaded = (
                FixedPrediction(),
                {"epoch": 3},
                "baseline",
                {"img_size": [2, 4], "resize_mode": "stretch"},
                "sigmoid",
            )
            stream = io.StringIO()
            with (
                patch.object(infer, "parse_args", return_value=args),
                patch.object(infer, "load_model", return_value=loaded),
                patch("torch.cuda.is_available", return_value=False),
                contextlib.redirect_stdout(stream),
            ):
                self.assertIsNone(infer.main())
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {
                    "best_000001_saliency.npy",
                    "best_000001_prob.npy",
                    "best_000001_gray.png",
                    "best_000001_overlay.png",
                },
            )
            saliency = np.load(output / "best_000001_saliency.npy")
            probability = np.load(output / "best_000001_prob.npy")
            self.assertEqual(saliency.dtype, np.float32)
            self.assertEqual(probability.dtype, np.float32)
            self.assertEqual(probability.shape, (2, 4))
            self.assertAlmostEqual(float(probability.sum()), 1.0)
            self.assertIn(
                "Ground truth not found automatically.", stream.getvalue()
            )
            self.assertTrue(
                stream.getvalue()
                .rstrip()
                .endswith(f"Saved to {output.resolve()}")
            )
