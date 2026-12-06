import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


RECORDING_FILES = (
    "rgb.mp4",
    "saliency.mp4",
    "sim_gaze_df.csv",
)
EXCLUDED_FILES = ("dt.mp4", "is.tar")


def recording(split, driver, session="001"):
    root = f"dataset/{split}/{driver}/001/{session}"
    return [f"{root}/{name}" for name in RECORDING_FILES]


def excluded_files(split, driver, session="001"):
    root = f"dataset/{split}/{driver}/001/{session}"
    return [f"{root}/{name}" for name in EXCLUDED_FILES]


class DatasetDownloadTest(unittest.TestCase):
    def test_default_download_includes_selected_modalities_and_every_source_split(self):
        repo_files = (
            recording("train", "C001")
            + recording("train", "C002")
            + recording("train", "C002", "002")
            + recording("val", "C001")
            + recording("val", "C003")
            + recording("challenge", "C004")
        )
        source_files = repo_files + sum(
            (
                excluded_files(split, driver)
                for split, driver in (
                    ("train", "C001"),
                    ("train", "C002"),
                    ("val", "C003"),
                    ("challenge", "C004"),
                )
            ),
            [],
        )
        downloads = []

        class FakeApi:
            def list_repo_files(self, **_kwargs):
                return source_files

        def fake_snapshot_download(**kwargs):
            downloads.append(kwargs)

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.HfApi = FakeApi
        fake_hub.snapshot_download = fake_snapshot_download

        script = Path(__file__).parents[1] / "scripts" / "dataset_download.py"
        with tempfile.TemporaryDirectory() as temp_dir:
            argv = [
                str(script),
                "--output-dir",
                str(Path(temp_dir) / "trainval"),
                "--test-output-dir",
                str(Path(temp_dir) / "test"),
            ]
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}), patch.object(
                sys, "argv", argv
            ):
                runpy.run_path(str(script), run_name="__main__")

        downloaded_files = [
            path
            for download in downloads
            for path in download["allow_patterns"]
        ]
        self.assertCountEqual(downloaded_files, repo_files)
        self.assertEqual(len(downloaded_files), 6 * len(RECORDING_FILES))
        self.assertFalse(any(path.endswith(EXCLUDED_FILES) for path in downloaded_files))
        self.assertCountEqual(
            downloads[1]["allow_patterns"],
            recording("train", "C002") + recording("train", "C002", "002"),
        )
        self.assertFalse(any(
            path.startswith("dataset/train/C002/")
            for path in downloads[0]["allow_patterns"]
        ))


if __name__ == "__main__":
    unittest.main()
