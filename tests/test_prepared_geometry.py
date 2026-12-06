import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from torchvision.io import write_jpeg

from dataset.dataset import DG360LiteDataset


class PreparedGeometryTests(unittest.TestCase):
    def make_recording(self, root):
        rec = root / 'C001' / '001' / '001'
        for kind, channels in [('rgb', 3), ('saliency', 1)]:
            (rec / kind).mkdir(parents=True)
            for index in (1, 2):
                write_jpeg(torch.full((channels, 224, 1120), 100, dtype=torch.uint8), str(rec / kind / f'{index:06d}.jpg'))
        pd.DataFrame({'Frame': [1, 2], 'gaze_x': [3200, 1600], 'gaze_y': [360, 180]}).to_csv(rec / 'sim_gaze_df.csv', index=False)
        info = {'version': 1, 'image_size': [224, 1120], 'gaze_source_size': [720, 6400], 'resize_mode': 'stretch', 'csv_coordinates': 'unchanged'}
        (rec / 'preprocessing.json').write_text(json.dumps(info))
        return rec

    def test_prepared_coordinates_scaled_once_in_both_protocols(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rec = self.make_recording(root)
            csv_before = (rec / 'sim_gaze_df.csv').read_bytes()
            for paper in (False, True):
                ds = DG360LiteDataset(root, T=1, skip_first=0, paper_protocol=paper)
                sample = ds[0]
                self.assertEqual(sample['fixation'][0, 112, 560].item(), 1)
                self.assertEqual(sample['fixation'].sum().item(), 2 if paper else 1)
                self.assertEqual(tuple(sample['rgb'].shape), (1, 3, 224, 1120))
            self.assertEqual((rec / 'sim_gaze_df.csv').read_bytes(), csv_before)

    def test_conflicting_or_missing_geometry_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rec = self.make_recording(root)
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                DG360LiteDataset(root, T=1, skip_first=0, gaze_source_size=(224, 1120))
            with self.assertRaisesRegex(ValueError, 'stretch'):
                DG360LiteDataset(root, T=1, skip_first=0, resize_mode='pad')
            (rec / 'preprocessing.json').unlink()
            (rec / 'rgb' / '.prepared').touch()
            with self.assertRaisesRegex(ValueError, 'Missing geometry'):
                DG360LiteDataset(root, T=1, skip_first=0)

    def test_declared_image_dimensions_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rec = self.make_recording(root)
            write_jpeg(torch.zeros((3, 72, 640), dtype=torch.uint8), str(rec / 'rgb' / '000001.jpg'))
            ds = DG360LiteDataset(root, T=1, skip_first=0)
            with self.assertRaisesRegex(ValueError, 'dimensions disagree'):
                ds[0]
