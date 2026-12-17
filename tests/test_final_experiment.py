import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from torchvision.io import write_jpeg

from dataset.dataset import DG360LiteDataset
from main import parse_args
from models.model_factory import EXPERIMENTS, build_model


class FinalExperimentTests(unittest.TestCase):
    def test_final_preset_reaches_model(self):
        args = parse_args(['--hparams', 'configs/hparams_e4_final.json', '--no-pretrained'])
        self.assertEqual(args.experiment, 'tsm_attn_pool')
        self.assertEqual(EXPERIMENTS[args.experiment]['input_frames'], 16)
        self.assertTrue(args.weighted_samples)
        self.assertTrue(args.augment)
        self.assertEqual(args.lr_drop_epoch, 0)
        self.assertEqual(args.batch_size * args.accumulation_steps, 8)
        model = build_model(args)
        self.assertEqual(model.decoder.dropout.p, args.dropout)
        model.eval()
        self.assertFalse(model.decoder.dropout.training)

    def test_colab_preset_differs_only_in_paths(self):
        path_keys = {'train_path', 'val_path', 'save_dir', 'init_weights'}
        local, colab = (
            json.loads(Path(f'configs/{name}.json').read_text(encoding='utf-8'))
            for name in ('hparams_e4_final', 'hparams_e4_final_colab')
        )
        self.assertEqual(local.keys(), colab.keys())
        self.assertEqual({key for key in local if local[key] != colab[key]}, path_keys)
        for key in path_keys:
            self.assertFalse(local[key].startswith('/'), key)
            self.assertTrue(colab[key].startswith('/content/'), key)

    def test_augmentation_preserves_temporal_and_target_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recording = root / 'C001/001/001'
            rgb = torch.full((3, 224, 1120), 100, dtype=torch.uint8)
            saliency = torch.zeros((1, 224, 1120), dtype=torch.uint8)
            saliency[:, 40:70, 250:280] = 200
            for kind, image in [('rgb', rgb), ('saliency', saliency)]:
                (recording / kind).mkdir(parents=True)
                for frame in range(1, 4):
                    write_jpeg(image, str(recording / kind / f'{frame:06d}.jpg'))
            pd.DataFrame({'Frame': [1, 2, 3], 'gaze_x': [1600] * 3, 'gaze_y': [180] * 3}).to_csv(recording / 'sim_gaze_df.csv', index=False)
            dataset = DG360LiteDataset(root, T=2, skip_first=0, paper_protocol=True, gaze_source_size=(720, 6400))
            original = dataset[0]
            dataset.augment = True
            with patch('dataset.dataset.torch.rand', return_value=torch.tensor(0.0)):
                augmented = dataset[0]
            torch.testing.assert_close(augmented['sal'], original['sal'].flip(-1))
            torch.testing.assert_close(augmented['fixation'], original['fixation'].flip(-1))
            torch.testing.assert_close(augmented['rgb'][0], augmented['rgb'][1])
            self.assertEqual(augmented['fixation'][0, 56, 839].item(), 1)
