import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd

from main import parse_args
from dataset.dataset import DG360LiteDataset, paper_fixation_frame_ids, make_fixation_mask


class HparamsTests(unittest.TestCase):
    def test_paper_gaze_canvas_and_rounding(self):
        gaze = pd.DataFrame({'gaze_x': [3200, 6399, float('nan')], 'gaze_y': [360, 360, 0]})
        mask = make_fixation_mask(gaze, (720, 6400), (224, 1120), paper_protocol=True)
        self.assertEqual(mask[0, 112, 560].item(), 1)
        self.assertEqual(mask.sum().item(), 1)

    def test_defaults_and_cli_override(self):
        args = parse_args([])
        self.assertTrue(args.paper_protocol)
        self.assertEqual(args.gaze_source_size, [720, 6400])
        args = parse_args(['--batch-size', '1', '--no-use-amp', '--experiment', 'tsm_attn_pool'])
        self.assertEqual(args.batch_size, 1)
        self.assertFalse(args.use_amp)
        self.assertEqual(args.experiment, 'tsm_attn_pool')

    def test_invalid_config_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            for config in ({'typo': 3}, {'batch_size': 'four'}, {'resize_mode': 'bad'}):
                path.write_text(json.dumps(config))
                with self.assertRaises(SystemExit):
                    parse_args(['--hparams', str(path)])

    def test_e2_e3_target_alignment(self):
        datasets = []
        for frames, offset in ((1, 15), (16, 0)):
            ds = DG360LiteDataset.__new__(DG360LiteDataset)
            ds.paper_protocol = True
            ds.data_len = [100]
            ds.T, ds.target_offset = frames, offset
            ds.stride, ds.skip_first, ds.clip_step = 1, 30, 16
            datasets.append(ds)
        self.assertEqual(datasets[0]._make_samples(), datasets[1]._make_samples())
        for ds in datasets:
            for _, start in ds._make_samples():
                self.assertLess(start + ds.target_offset + ds.T - 1, 100)
        ids = list(range(1, 101))
        windows = [paper_fixation_frame_ids(ids, 30, ds.T + ds.target_offset, 1) for ds in datasets]
        self.assertEqual(windows[0], windows[1])
