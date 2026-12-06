import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from main import parse_args
from train import Trainer


class TinyModel(torch.nn.Linear):
    def load_checkpoint_weights(self, state):
        self.load_state_dict(state)


def trainer_for_test(folder, *, epochs, drop_epoch=1, patience=10):
    trainer = Trainer.__new__(Trainer)
    trainer.args = parse_args([
        '--num-epochs', str(epochs), '--lr-drop-epoch', str(drop_epoch),
        '--early-stopping-patience', str(patience),
    ])
    trainer.device = torch.device('cpu')
    trainer.experiment = 'baseline'
    trainer.model = TinyModel(1, 1)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=trainer.args.lr)
    trainer.scheduler = (
        torch.optim.lr_scheduler.MultiStepLR(trainer.optimizer, [drop_epoch], gamma=0.1)
        if drop_epoch else None
    )
    trainer.scaler = torch.amp.GradScaler('cuda', enabled=False)
    trainer.logger = SimpleNamespace(save_dir=str(folder), log_epoch=Mock(), log=Mock(), flush=Mock(), close=Mock())
    trainer.epochs_run = 0
    trainer.best_val_loss = float('inf')
    trainer.epochs_without_improvement = 0
    trainer.optimizer_updates = 0
    trainer.observed_lrs = []

    def run_epoch(epoch, training):
        if training:
            trainer.observed_lrs.append(trainer.optimizer.param_groups[0]['lr'])
            trainer.optimizer.zero_grad()
            trainer.model(torch.ones(1, 1)).sum().backward()
            trainer.optimizer.step()
            trainer.optimizer_updates += 1
        return 1.0 + epoch, {'KLD': 1.0, 'CC': 0.5, 'SIM': 0.4, 'NSS': 2.0}

    trainer._run_epoch = run_epoch
    return trainer


class LRScheduleTests(unittest.TestCase):
    def test_drop_after_first_epoch_and_early_stopping_retains_best(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = trainer_for_test(folder, epochs=6, patience=2)
            trainer.train()
            self.assertEqual(trainer.observed_lrs, [1e-4, 1e-5, 1e-5])
            best = torch.load(Path(folder)/'best.pt', weights_only=True)
            last = torch.load(Path(folder)/'last.pt', weights_only=True)
            self.assertEqual(best['epoch'], 0)
            self.assertEqual(last['epoch'], 2)
            self.assertEqual(best['scheduler']['last_epoch'], 1)
            self.assertEqual(best['optimizer']['param_groups'][0]['lr'], 1e-5)

    def test_resume_before_and_after_drop_matches_uninterrupted_training(self):
        for milestone, completed in [(1, 1), (1, 2), (2, 1)]:
            with self.subTest(milestone=milestone, completed=completed):
                with tempfile.TemporaryDirectory() as folder:
                    torch.manual_seed(123)
                    reference = trainer_for_test(folder, epochs=4, drop_epoch=milestone)
                    reference.train()
                    torch.manual_seed(123)
                    partial = trainer_for_test(folder, epochs=completed, drop_epoch=milestone)
                    partial.train()
                    resumed = trainer_for_test(folder, epochs=4, drop_epoch=milestone)
                    resumed.load_checkpoint(Path(folder)/'last.pt')
                    resumed.train()
                    self.assertEqual(partial.observed_lrs + resumed.observed_lrs, reference.observed_lrs)
                    self.assertEqual(resumed.scheduler.state_dict(), reference.scheduler.state_dict())
                    for key, tensor in reference.model.state_dict().items():
                        torch.testing.assert_close(resumed.model.state_dict()[key], tensor)

    def test_legacy_fixed_lr_checkpoint_still_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = trainer_for_test(folder, epochs=1, drop_epoch=0)
            trainer.train()
            path = Path(folder)/'last.pt'
            checkpoint = torch.load(path, weights_only=True)
            checkpoint.pop('scheduler')
            checkpoint['args'].pop('lr_drop_epoch')
            checkpoint['args'].pop('lr_drop_factor')
            torch.save(checkpoint, path)
            resumed = trainer_for_test(folder, epochs=2, drop_epoch=0)
            resumed.load_checkpoint(path)
            resumed.train()
            self.assertEqual(resumed.observed_lrs, [1e-4])
            changed = trainer_for_test(folder, epochs=2, drop_epoch=1)
            with self.assertRaisesRegex(ValueError, 'different or unverifiable'):
                changed.load_checkpoint(path)
