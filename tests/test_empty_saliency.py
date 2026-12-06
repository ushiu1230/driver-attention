import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from dataset.dataset import DG360LiteDataset
from main import parse_args
from train import Trainer


def synthetic_dataset(folder, distributions):
    dataset = DG360LiteDataset.__new__(DG360LiteDataset)
    dataset.img_size = (2, 2)
    dataset.samples = [(0, index) for index in range(len(distributions))]
    dataset._target_saliency_distribution = Mock(side_effect=lambda index: distributions[index])
    dataset._weight_cache_paths = Mock(return_value=(Path(folder)/'prior.pt', Path(folder)/'weights.pt'))
    return dataset


class EmptySaliencyTests(unittest.TestCase):
    def test_prior_and_weights_skip_empty_preserving_sample_indices_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            left = torch.tensor([[[1., 0.], [0., 0.]]])
            right = torch.tensor([[[0., 1.], [0., 0.]]])
            prior = (left + right) / 2
            dataset = synthetic_dataset(folder, [left, None, right, prior])
            torch.testing.assert_close(dataset.get_avg_saliency(), prior)
            weights = dataset.get_sample_weights()
            torch.testing.assert_close(weights, torch.tensor([torch.log(torch.tensor(2.)), 0., torch.log(torch.tensor(2.)), 0.]))
            self.assertEqual(dataset.valid_saliency_samples.tolist(), [True, False, True, True])
            dataset._target_saliency_distribution.reset_mock()
            torch.testing.assert_close(dataset.get_sample_weights(), weights)
            dataset._target_saliency_distribution.assert_not_called()

    def test_empty_targets_keep_zero_weight_after_trainer_clipping(self):
        with tempfile.TemporaryDirectory() as folder:
            left = torch.tensor([[[1., 0.], [0., 0.]]])
            right = torch.tensor([[[0., 1.], [0., 0.]]])
            dataset = synthetic_dataset(folder, [left, None, right, (left+right)/2])
            args = parse_args(['--hparams', 'configs/hparams_e4_final.json', '--no-use-amp', '--no-logs', '--init-weights', '', '--num-workers', '0', '--save-dir', folder])
            model = torch.nn.Linear(1, 1)
            model.backbone = torch.nn.Module()
            model.backbone.features = torch.nn.Sequential(torch.nn.Linear(1, 1))
            with patch.object(Trainer, '_make_dataset', return_value=dataset), patch('train.build_model', return_value=model), patch('torch.cuda.is_available', return_value=False):
                trainer = Trainer('empty-target-test', args)
            self.assertEqual(trainer.train_sample_weights[1].item(), 0)
            self.assertGreater(trainer.train_sample_weights[3].item(), 0)
            self.assertAlmostEqual(trainer.train_sample_weights[dataset.valid_saliency_samples].mean().item(), 1.0, places=6)
            trainer.logger.close()

    def test_all_empty_prior_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = synthetic_dataset(folder, [None, None])
            with self.assertRaisesRegex(RuntimeError, 'No non-empty'):
                dataset.get_avg_saliency()
            self.assertFalse((Path(folder)/'prior.pt').exists())

    def test_train_filter_discards_empty_and_normalizes_only_valid_target(self):
        context = SimpleNamespace(device=torch.device('cpu'), args=SimpleNamespace(w_nss=0, paper_protocol=True))
        batch = {'rgb': torch.zeros(2, 1, 3, 2, 2),
                 'sal': torch.stack([torch.zeros(1, 2, 2), torch.ones(1, 2, 2)]),
                 'mask': torch.ones(2, 1, 2, 2), 'fixation': torch.ones(2, 1, 2, 2),
                 'sample_idx': torch.tensor([0, 1])}
        _, target, _, _, indices, _ = Trainer._valid_samples(context, batch)
        self.assertEqual(indices.tolist(), [1])
        self.assertEqual(target.sum().item(), 1)
        self.assertEqual(context._last_filter_counts['empty_saliency'], 1)
        batch['sal'][1, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
            Trainer._valid_samples(context, batch)
