import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from main import parse_args
from scripts.audit.render_record_audit import images_by_frame
from train import Trainer
from utils.frames import list_jpg_frames
from utils.saliency import normalize_saliency_targets
from utils.validation import validate_training_args


class ValidationTests(unittest.TestCase):
    def test_cli_and_trainer_reject_the_same_settings(self):
        invalid = {
            'num_epochs': 0, 'batch_size': 0, 'accumulation_steps': 0,
            'num_workers': -1, 'prefetch_factor': 0, 'backbone_lr_scale': 0,
            'early_stopping_patience': 0, 'lr_drop_factor': 1, 'clip_step': 0,
            'log_interval': 0, 'w_sal': 0, 'w_kld': -1, 'lr': 0, 'dropout': 1,
        }
        validate_training_args(parse_args([]))
        trainer = Trainer.__new__(Trainer)
        for name, value in invalid.items():
            args = parse_args([])
            setattr(args, name, value)
            for validate in (validate_training_args, trainer._validate_args):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    validate(args)

    def test_trainer_keeps_defaults_for_optional_settings(self):
        values = vars(parse_args([]))
        for name in ('lr_drop_epoch', 'lr_drop_factor', 'prefetch_factor',
                     'freeze_backbone_stages', 'backbone_lr_scale'):
            del values[name]
        args = Namespace(**values)
        Trainer.__new__(Trainer)._validate_args(args)
        self.assertEqual((args.lr_drop_epoch, args.lr_drop_factor), (0, 0.1))


class SaliencyTargetTests(unittest.TestCase):
    def test_masked_pixels_are_excluded_and_empty_targets_flagged(self):
        target = torch.tensor([[[[1., 3.], [4., 9.]]], [[[0., 0.], [0., 5.]]]])
        mask = torch.tensor([[[[True, True], [True, False]]]]).expand(2, 1, 2, 2)
        normalized, has_mass = normalize_saliency_targets(target, mask)
        self.assertEqual(has_mass.tolist(), [True, False])
        torch.testing.assert_close(normalized[0, 0], torch.tensor([[.125, .375], [.5, 0.]]))
        self.assertEqual(normalized[1].abs().sum().item(), 0)


class FrameListingTests(unittest.TestCase):
    def test_numeric_order_and_filtering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('10.jpg', '2.JPEG', 'cover.jpg', '1.png'):
                (root / name).touch()
            (root / '3.jpg').mkdir()
            self.assertEqual([p.name for p in list_jpg_frames(root)], ['2.JPEG', '10.jpg', 'cover.jpg'])

    def test_duplicate_frame_ids_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('000001.jpg', '1.jpg'):
                (Path(folder) / name).touch()
            with self.assertRaisesRegex(ValueError, 'Duplicate frame'):
                images_by_frame(Path(folder))


if __name__ == '__main__':
    unittest.main()
