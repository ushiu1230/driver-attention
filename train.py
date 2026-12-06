"""Coordinate saliency training, evaluation and checkpoint restoration."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dataset import DG360LiteDataset
from models.model_factory import EXPERIMENTS, build_model
from utils.losses import SaliencyLoss
from utils.metrics import SaliencyMetrics
from utils.tflogger import TFLogger


class Trainer:
    """Train DriverGazeNet with the DriverGaze360 dataset."""

    def __init__(self, run_id: str, args: Namespace) -> None:
        """Initialize datasets, training state and checkpoint handling.

        Args:
            run_id: Name used for run outputs.
            args: Parsed training configuration.
        """
        self._validate_args(args)

        self.run_id = run_id
        self.args = args
        self.experiment = args.experiment
        self.experiment_config = EXPERIMENTS[self.experiment]
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_amp = args.use_amp and self.device.type == "cuda"
        self.epochs_run = 0
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0
        self.optimizer_updates = 0

        self.logger = TFLogger(run_id, args.save_dir, args=args)
        if args.use_amp and not self.use_amp:
            print(
                "AMP requested but CUDA is unavailable; using full precision."
            )
        if self.use_amp:
            print(f"Using AMP on {self.device}")

        self.train_ds = self._make_dataset(
            args.train_path, augment=args.augment
        )
        self.val_ds = self._make_dataset(args.val_path, augment=False)
        self._configure_sample_weights(args)

        self._configure_loaders(args)

        self.model = build_model(args).to(self.device)
        self._freeze_backbone(args)

        self._configure_optimizer(args)
        if args.init_weights:
            self.initialize_weights(args.init_weights)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.criterion = SaliencyLoss(
            lambda_kld=args.w_kld,
            lambda_cc=args.w_cc,
            lambda_mse=args.w_mse,
            lambda_nss=args.w_nss,
            lambda_sal=args.w_sal,
            profile=getattr(args, "loss_profile", "project"),
        )
        self.metrics = SaliencyMetrics()

        if args.resume:
            if not args.ckpt:
                raise ValueError("--resume requires --ckpt")
            self.load_checkpoint(args.ckpt)

        print(
            f"Train: {len(self.train_ds)} samples "
            f"| validation: {len(self.val_ds)} "
            f"| experiment={self.experiment} | device={self.device} "
            f"| batch={args.batch_size} x "
            f"accumulation={args.accumulation_steps} "
            f"(effective batch={args.batch_size * args.accumulation_steps})"
        )
        if self.frozen_backbone_stages:
            trainable = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            print(f"Trainable parameters after freezing: {trainable:,}")

    def initialize_weights(self, checkpoint_path: str | Path) -> None:
        """Load compatible model weights without restoring training progress.

        Args:
            checkpoint_path: File containing compatible model weights.
        """
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Initialization checkpoint not found: {path}"
            )
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=True
        )
        if not isinstance(checkpoint, dict) or not isinstance(
            checkpoint.get("model"), dict
        ):
            raise ValueError(
                "Initialization checkpoint must contain a model state dict."
            )
        if checkpoint.get("experiment") != self.experiment:
            raise ValueError(
                "Initialization checkpoint experiment "
                f"{checkpoint.get('experiment')!r} does not match the current "
                f"experiment {self.experiment!r}."
            )
        source_output = checkpoint.get("output", "legacy/unspecified")
        if source_output != "sigmoid":
            print(
                "Initializing sigmoid-output model from checkpoint marked "
                f"{source_output}; weights load, but prediction calibration "
                "changes."
            )
        self.model.load_checkpoint_weights(checkpoint["model"])
        print(
            f"Initialized model weights from {path}; optimizer and training "
            "progress start fresh."
        )

    def _make_dataset(
        self, root: str | Path, augment: bool = False
    ) -> DG360LiteDataset:
        """Build a dataset using the current experiment settings."""
        return DG360LiteDataset(
            root=root,
            T=self.experiment_config["input_frames"],
            frame_stride=self.args.frame_stride,
            clip_step=self.args.clip_step,
            img_size=tuple(self.args.img_size),
            skip_first=self.args.skip_first,
            target_offset=self.experiment_config["target_offset"],
            augment=augment,
            resize_mode=self.args.resize_mode,
            paper_protocol=getattr(self.args, "paper_protocol", False),
            gaze_source_size=getattr(self.args, "gaze_source_size", None),
        )

    def _predict_saliency(
        self, rgb: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Predict saliency with autocast and clear invalid image pixels."""
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_amp,
        ):
            prediction = self.model(rgb)

        valid = mask > 0
        if not valid.flatten(1).any(dim=1).all():
            raise ValueError("A batch item has no valid image pixels")
        return prediction.float().masked_fill(~valid, 0.0)

    def _valid_samples(self, batch: dict[str, torch.Tensor]) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        """Filter invalid samples and retain the existing tuple contract.

        Args:
            batch: Collated RGB, target, mask, fixation and sample indices.

        Returns:
            RGB, normalized targets, masks, fixations, indices and the
            missing-fixation count. Also updates the existing filter counters.
        """
        rgb = batch["rgb"].to(self.device, non_blocking=True)
        target = batch["sal"].to(self.device, non_blocking=True).float()
        mask = batch["mask"].to(self.device, non_blocking=True) > 0
        fixation = batch["fixation"].to(self.device, non_blocking=True) > 0
        sample_idx = batch["sample_idx"].to(self.device, non_blocking=True)
        if not torch.isfinite(target).all() or (target < 0).any():
            raise ValueError(
                "Saliency targets must be finite and non-negative"
            )
        target = target.masked_fill(~mask, 0)
        target_mass = target.flatten(1).sum(dim=1, keepdim=True)
        valid_target = target_mass.squeeze(1) > 0
        self._last_filter_counts = {
            "empty_saliency": int((~valid_target).sum().item())
        }
        valid = valid_target.clone()
        target = target / target_mass.clamp_min(
            torch.finfo(target.dtype).tiny
        ).view(-1, 1, 1, 1)
        missing_fixation_count = 0
        missing_target_count = 0
        if self.args.w_nss or getattr(self.args, "paper_protocol", False):
            has_fixation = fixation.flatten(1).any(dim=1)
            missing_fixation_count = int(
                (valid_target & ~has_fixation).sum().item()
            )
            valid &= has_fixation
        return (
            rgb[valid],
            target[valid],
            mask[valid],
            fixation[valid],
            sample_idx[valid],
            missing_fixation_count,
        )

    def _optimizer_step(self, accumulated_micro_batches: int) -> None:
        """Correct accumulated gradients and update the optimizer."""
        self.scaler.unscale_(self.optimizer)
        if accumulated_micro_batches < self.args.accumulation_steps:
            correction = (
                self.args.accumulation_steps / accumulated_micro_batches
            )
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
        if self.args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.args.grad_clip
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_updates += 1

    def _set_model_mode(self, training: bool) -> None:
        """Set training mode while keeping frozen backbone statistics fixed."""
        self.model.train(training)
        frozen_stages = getattr(self, "frozen_backbone_stages", 0)
        if frozen_stages:
            for block in self.model.backbone.features[:frozen_stages]:
                block.eval()

    def _run_epoch(
        self, epoch: int, training: bool
    ) -> tuple[float, dict[str, float]]:
        """Run one epoch and return mean loss and finite-sample metrics.

        Args:
            epoch: Zero-based epoch used for logging.
            training: Whether to compute gradients and update model weights.

        Returns:
            Mean loss and a dictionary of KLD, CC, SIM and NSS means.
        """
        self._set_model_mode(training)
        loader = self.train_dl if training else self.val_dl
        phase = "train" if training else "val"
        loss_total = 0.0
        metric_totals = {
            "KLD": 0.0,
            "CC": 0.0,
            "SIM": 0.0,
            "NSS": 0.0,
        }
        metric_counts = {name: 0 for name in metric_totals}
        sample_count = 0
        missing_target_count = 0
        missing_fixation_count = 0
        accumulated_micro_batches = 0
        progress = tqdm(
            loader,
            total=len(loader),
            desc=f"Epoch {epoch + 1} | {phase}",
            disable=not self.args.progress,
        )

        for step, batch in enumerate(progress):
            (
                rgb,
                target,
                mask,
                fixation,
                sample_idx,
                missing_fixations,
            ) = self._valid_samples(batch)
            missing_fixation_count += missing_fixations
            missing_target_count += self._last_filter_counts["empty_saliency"]
            if rgb.shape[0] == 0:
                continue

            if training and accumulated_micro_batches == 0:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                prediction = self._predict_saliency(rgb, mask)
                sample_weights = (
                    self.train_sample_weights[sample_idx]
                    if training and self.train_sample_weights is not None
                    else None
                )
                loss = self.criterion(
                    prediction,
                    target,
                    mask,
                    fixation=fixation,
                    sample_weights=sample_weights,
                )
                if training:
                    self.scaler.scale(
                        loss / self.args.accumulation_steps
                    ).backward()
                    accumulated_micro_batches += 1
                    if (
                        accumulated_micro_batches
                        == self.args.accumulation_steps
                    ):
                        self._optimizer_step(accumulated_micro_batches)
                        accumulated_micro_batches = 0

            batch_count = rgb.shape[0]
            loss_total += loss.detach().item() * batch_count
            batch_metrics = self.metrics(
                prediction.detach(), target, mask, fixation=fixation
            )
            self._accumulate_metrics(
                batch_metrics, metric_totals, metric_counts
            )
            sample_count += batch_count

            if step % self.args.log_interval == 0:
                self.logger.log(
                    {"loss": loss.detach()},
                    phase,
                    step=epoch * len(loader) + step,
                )
                if step == 0:
                    self.logger.log_images(
                        rgb,
                        prediction,
                        target,
                        phase=f"{phase}/sal",
                        step=epoch,
                    )

        if training and accumulated_micro_batches:
            self._optimizer_step(accumulated_micro_batches)

        if sample_count == 0:
            if missing_fixation_count:
                raise RuntimeError(
                    "No samples with valid target-frame "
                    "fixation were found in "
                    f"{phase} data; excluded {missing_fixation_count} samples."
                )
            raise RuntimeError(
                f"No non-empty saliency maps were found in {phase} data"
            )
        if missing_fixation_count:
            print(
                f"{phase}: excluded {missing_fixation_count} "
                "samples without fixation"
            )
        if getattr(self.args, "paper_protocol", False):
            print(
                f"{phase}: retained "
                f"{sample_count}/{len(loader.dataset)} samples; "
                f"empty saliency={missing_target_count}, "
                f"empty fixation={missing_fixation_count}"
            )

        mean_loss = loss_total / sample_count
        metrics = {
            name: (
                metric_totals[name] / metric_counts[name]
                if metric_counts[name]
                else float("nan")
            )
            for name in metric_totals
        }
        if not metric_counts["NSS"]:
            print(
                f"{phase}: NSS unavailable; no samples contain valid fixations"
            )
        return mean_loss, metrics

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        val_metrics: dict[str, float],
        filename: str,
    ) -> None:
        """Write the current training state to the requested checkpoint file.

        Args:
            epoch: Zero-based completed epoch.
            val_loss: Validation loss to include in the checkpoint.
            val_metrics: Validation metrics to include in the checkpoint.
            filename: Output filename relative to the logger directory.
        """
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None
            ),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "epochs_without_improvement": self.epochs_without_improvement,
            "optimizer_updates": self.optimizer_updates,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "experiment": self.experiment,
            "output": "sigmoid",
            "decoder_norm": "bn",
            "args": vars(self.args),
        }
        out_path = Path(self.logger.save_dir) / filename
        torch.save(checkpoint, out_path)
        print(f"Saved checkpoint: {out_path}")

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Restore a compatible checkpoint in the original validation order.

        Args:
            checkpoint_path: File containing the saved training state.
        """
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=True
        )
        self._validate_resume_settings(checkpoint)

        self.model.load_checkpoint_weights(checkpoint["model"])
        optimizer_state = self._migrate_optimizer_state(checkpoint)
        scheduler_state = self._validate_resume_schedule(
            checkpoint, optimizer_state
        )
        self.optimizer.load_state_dict(optimizer_state)
        if self.scheduler is not None:
            self.scheduler.load_state_dict(scheduler_state)
        if "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.epochs_run = int(checkpoint["epoch"]) + 1
        self.best_val_loss = float(
            checkpoint.get("best_val_loss", float("inf"))
        )
        self.epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        self.optimizer_updates = int(checkpoint.get("optimizer_updates", 0))

    def train(self) -> None:
        """Train until stopping and close the logger on exit."""
        try:
            for epoch in range(self.epochs_run, self.args.num_epochs):
                train_loss, _ = self._run_epoch(epoch, training=True)
                val_loss, val_metrics = self._run_epoch(epoch, training=False)
                improved = val_loss < self.best_val_loss
                if improved:
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1

                current_lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch + 1:02d}: train loss={train_loss:.6f} | "
                    f"val loss={val_loss:.6f} KLD={val_metrics['KLD']:.4f} "
                    f"CC={val_metrics['CC']:.4f} "
                    f"SIM={val_metrics['SIM']:.4f} "
                    f"NSS={val_metrics['NSS']:.4f} "
                    f"lr={current_lr:.2e}"
                )
                self.logger.log_epoch(
                    train_loss, val_loss, val_metrics, epoch + 1
                )
                self.logger.log({"lr": current_lr}, "epoch", epoch + 1)
                if self.scheduler is not None:
                    previous_lrs = self.scheduler.get_last_lr()
                    self.scheduler.step()
                    if self.scheduler.get_last_lr() != previous_lrs:
                        print(
                            f"LR reduced for epoch {epoch + 2}: "
                            f"{self.scheduler.get_last_lr()}",
                            flush=True,
                        )
                self.save_checkpoint(epoch, val_loss, val_metrics, "last.pt")
                if improved:
                    self.save_checkpoint(
                        epoch, val_loss, val_metrics, "best.pt"
                    )
                self.logger.flush()
                if (
                    self.epochs_without_improvement
                    >= self.args.early_stopping_patience
                ):
                    print(
                        "Early stopping: validation loss did not improve for "
                        f"{self.epochs_without_improvement} epochs."
                    )
                    break
        finally:
            self.logger.close()

    def _validate_args(self, args: Namespace) -> None:
        """Validate constructor settings and populate scheduler defaults."""
        if args.experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {args.experiment}")
        if args.batch_size < 1 or args.num_epochs < 1:
            raise ValueError(
                "batch size and number of epochs must be positive"
            )
        if args.accumulation_steps < 1:
            raise ValueError("accumulation steps must be positive")
        if args.early_stopping_patience < 1:
            raise ValueError("early-stopping patience must be positive")
        args.lr_drop_epoch = getattr(args, "lr_drop_epoch", 0)
        args.lr_drop_factor = getattr(args, "lr_drop_factor", 0.1)
        if args.lr_drop_epoch < 0 or not 0 < args.lr_drop_factor < 1:
            raise ValueError(
                "lr-drop-epoch must be non-negative "
                "and lr-drop-factor between 0 and 1"
            )
        if args.num_workers < 0:
            raise ValueError("num-workers must be non-negative")
        if (
            args.w_sal <= 0
            or args.w_kld < 0
            or args.w_cc < 0
            or args.w_mse < 0
            or args.w_nss < 0
        ):
            raise ValueError("loss weights must be non-negative")

    def _configure_sample_weights(self, args: Namespace) -> None:
        """Clip valid sample weights and keep empty targets at zero."""
        self.train_sample_weights = None
        if not args.weighted_samples:
            return

        raw_weights = self.train_ds.get_sample_weights(
            cache_dir=Path(args.save_dir) / "dataset_cache"
        )
        if not torch.isfinite(raw_weights).all() or (raw_weights < 0).any():
            raise ValueError("Computed KLD sample weights are invalid")
        valid_samples = self.train_ds.valid_saliency_samples
        valid_weights = raw_weights[valid_samples]
        lower = torch.quantile(valid_weights, 0.20)
        upper = torch.quantile(valid_weights, 0.80)
        clipped_valid_weights = valid_weights.clamp(min=lower, max=upper)
        mean_weight = clipped_valid_weights.mean()
        if mean_weight <= torch.finfo(clipped_valid_weights.dtype).eps:
            print(
                "KLD sample weights have no usable variation; "
                "falling back to uniform training weights."
            )
            clipped_valid_weights.fill_(1.0)
        else:
            clipped_valid_weights /= mean_weight
        clipped_weights = torch.zeros_like(raw_weights)
        clipped_weights[valid_samples] = clipped_valid_weights
        self.train_sample_weights = clipped_weights.to(self.device)
        print(
            "KLD sample weighting enabled: "
            f"{int(valid_samples.sum())}/{len(clipped_weights)} "
            "valid targets, clipped to "
            f"[{lower.item():.6g}, {upper.item():.6g}] and mean-normalized."
        )

    def _configure_loaders(self, args: Namespace) -> None:
        """Create loaders using the existing worker policy."""
        worker_options = {}
        if args.num_workers > 0:
            worker_options = {
                "persistent_workers": True,
                "prefetch_factor": getattr(args, "prefetch_factor", 1),
            }
        self.train_dl = DataLoader(
            self.train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=self.device.type == "cuda",
            **worker_options,
        )
        self.val_dl = DataLoader(
            self.val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=self.device.type == "cuda",
            **worker_options,
        )

    def _freeze_backbone(self, args: Namespace) -> None:
        """Freeze the requested backbone blocks and record their count."""
        feature_blocks = self.model.backbone.features
        frozen_stages = int(getattr(args, "freeze_backbone_stages", 0))
        if getattr(args, "freeze_backbone", False):
            frozen_stages = len(feature_blocks)
        if frozen_stages < 0 or frozen_stages > len(feature_blocks):
            raise ValueError(
                "freeze_backbone_stages must be "
                f"between 0 and {len(feature_blocks)}"
            )
        self.frozen_backbone_stages = frozen_stages
        for block in feature_blocks[:frozen_stages]:
            block.requires_grad_(False)
        if frozen_stages:
            print(
                f"Frozen first {frozen_stages}/{len(feature_blocks)} "
                "backbone blocks, including BatchNorm statistics."
            )

    def _configure_optimizer(self, args: Namespace) -> None:
        """Create optimizer groups and the optional LR schedule."""
        backbone_lr_scale = float(getattr(args, "backbone_lr_scale", 1.0))
        if backbone_lr_scale == 1.0:
            parameter_groups = [
                {
                    "params": list(self.model.parameters()),
                    "lr": args.lr,
                    "name": "all",
                }
            ]
        else:
            parameter_groups = [
                {
                    "params": list(self.model.backbone.parameters()),
                    "lr": args.lr * backbone_lr_scale,
                    "name": "backbone",
                },
                {
                    "params": [
                        p
                        for name, p in self.model.named_parameters()
                        if not name.startswith("backbone.")
                    ],
                    "lr": args.lr,
                    "name": "temporal_pool_decoder",
                },
            ]
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )
        self.scheduler = (
            torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=[args.lr_drop_epoch],
                gamma=args.lr_drop_factor,
            )
            if args.lr_drop_epoch
            else None
        )

    def _validate_resume_settings(self, checkpoint: dict[str, Any]) -> None:
        """Validate the saved configuration before restoring state."""
        saved_args = checkpoint.get("args")
        if not isinstance(saved_args, dict):
            raise ValueError(
                "Checkpoint does not contain training arguments, so its loss "
                "configuration cannot be verified. Start a new run instead."
            )
        if any(name not in saved_args for name in ("w_cc", "w_mse")):
            raise ValueError(
                "Checkpoint is missing loss weights, so its objective cannot "
                "be verified. Start a new run instead."
            )
        saved_loss_weights = {
            "w_sal": saved_args.get("w_sal", 1.0),
            "w_kld": saved_args.get("w_kld", 0.0),
            "w_cc": saved_args["w_cc"],
            "w_mse": saved_args["w_mse"],
            "w_nss": saved_args.get("w_nss", 0.0),
        }
        changed_weights = [
            f"{name}: checkpoint={saved_weight}, "
            f"current={getattr(self.args, name)}"
            for name, saved_weight in saved_loss_weights.items()
            if float(saved_weight) != float(getattr(self.args, name))
        ]
        if changed_weights:
            raise ValueError(
                "Cannot resume with different loss weights ("
                + ", ".join(changed_weights)
                + "). Use a new run name to train with the new objective."
            )
        training_settings = (
            "clip_step",
            "frame_stride",
            "accumulation_steps",
            "paper_protocol",
            "gaze_source_size",
            "loss_profile",
            "weighted_samples",
            "img_size",
            "resize_mode",
            "lr",
            "lr_drop_epoch",
            "lr_drop_factor",
            "weight_decay",
            "dropout",
            "augment",
            "freeze_backbone",
            "freeze_backbone_stages",
            "backbone_lr_scale",
        )
        legacy_defaults = {
            "accumulation_steps": 1,
            "weighted_samples": False,
            "resize_mode": "pad",
            "dropout": 0.0,
            "augment": False,
            "freeze_backbone": False,
            "paper_protocol": False,
            "loss_profile": "project",
            "freeze_backbone_stages": 0,
            "backbone_lr_scale": 1.0,
            "lr_drop_epoch": 0,
            "lr_drop_factor": 0.1,
        }
        changed_settings = [
            f"{name}: checkpoint="
            f"{saved_args.get(name, legacy_defaults.get(name, '<missing>'))}, "
            f"current={getattr(self.args, name)}"
            for name in training_settings
            if saved_args.get(name, legacy_defaults.get(name, "<missing>"))
            != getattr(self.args, name)
        ]
        if changed_settings:
            raise ValueError(
                "Cannot resume with different or "
                "unverifiable training settings ("
                + ", ".join(changed_settings)
                + "). Use the original settings or start a new run."
            )
        saved_early_stopping_patience = saved_args.get(
            "early_stopping_patience"
        )
        if saved_early_stopping_patience is None:
            raise ValueError(
                "Checkpoint is missing early-stopping patience, so its "
                "training configuration cannot be verified."
            )
        if self.args.early_stopping_patience < saved_early_stopping_patience:
            raise ValueError(
                "Cannot resume with a lower early-stopping patience than the "
                f"checkpoint ({self.args.early_stopping_patience} < "
                f"{saved_early_stopping_patience})."
            )
        if self.args.early_stopping_patience > saved_early_stopping_patience:
            print(
                "Extending early-stopping patience from "
                f"{saved_early_stopping_patience} to "
                f"{self.args.early_stopping_patience} epochs."
            )
        if checkpoint.get("output", "sigmoid") != "sigmoid":
            raise ValueError(
                "Cannot resume a checkpoint trained with a different output "
                "activation. Start a new run."
            )

    def _migrate_optimizer_state(
        self, checkpoint: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply the existing legacy temporal-PE optimizer migration."""
        optimizer_state = checkpoint["optimizer"]
        temporal_pe_key = "temporal_pe.temporal_pe"
        if temporal_pe_key in checkpoint["model"]:
            optimizer_state = optimizer_state.copy()
            optimizer_state["param_groups"] = [
                {**group, "params": list(group["params"])}
                for group in optimizer_state["param_groups"]
            ]
            current_groups = self.optimizer.state_dict()["param_groups"]
            if len(optimizer_state["param_groups"]) != len(current_groups):
                raise ValueError(
                    "Cannot resume this pre-PE "
                    "checkpoint because its optimizer "
                    "parameter groups do not match the current model."
                )
            group_deltas = [
                len(saved["params"]) - len(current["params"])
                for saved, current in zip(
                    optimizer_state["param_groups"], current_groups
                )
            ]
            if group_deltas.count(1) != 1 or any(
                delta not in (0, 1) for delta in group_deltas
            ):
                raise ValueError(
                    "Cannot resume this pre-PE "
                    "checkpoint because its optimizer "
                    "parameter layout does not match the current model."
                )
            pe_group_index = group_deltas.index(1)
            pe_index = sum(1 for _ in self.model.backbone.parameters())
            if (
                pe_group_index != 0
                or len(optimizer_state["param_groups"]) != 1
            ):
                raise ValueError(
                    "Cannot safely migrate optimizer "
                    "state for this legacy PE checkpoint."
                )
            pe_parameter_id = optimizer_state["param_groups"][0]["params"].pop(
                pe_index
            )
            optimizer_state["state"].pop(pe_parameter_id, None)
            print(
                "Removed legacy PE weights and optimizer state while resuming."
            )
        return optimizer_state

    def _validate_resume_schedule(
        self, checkpoint: dict[str, Any], optimizer_state: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Validate saved learning rates and return scheduler state."""
        checkpoint_lrs = [
            float(group["lr"])
            for group in optimizer_state["param_groups"]
            if "lr" in group
        ]
        expected_lrs = [
            float(group["lr"]) for group in self.optimizer.param_groups
        ]
        scheduler_state = checkpoint.get("scheduler")
        if self.scheduler is not None:
            if not isinstance(scheduler_state, dict):
                raise ValueError(
                    "Scheduled training requires scheduler "
                    "state in the resume checkpoint"
                )
            completed_epochs = int(checkpoint["epoch"]) + 1
            if scheduler_state.get("last_epoch") != completed_epochs:
                raise ValueError(
                    "Scheduler epoch does not match the resume checkpoint"
                )
            if completed_epochs >= self.args.lr_drop_epoch:
                expected_lrs = [
                    lr * self.args.lr_drop_factor for lr in expected_lrs
                ]
            if scheduler_state.get("_last_lr") != checkpoint_lrs:
                raise ValueError(
                    "Scheduler learning rates do not match optimizer state"
                )
        elif scheduler_state is not None:
            raise ValueError(
                "Resume checkpoint uses LR scheduling; "
                "enable its original schedule"
            )
        if checkpoint_lrs != expected_lrs:
            raise ValueError(
                "Cannot resume a checkpoint whose optimizer learning rate is "
                "inconsistent with the configured "
                "learning-rate schedule. Start a new run."
            )
        return scheduler_state

    @staticmethod
    def _accumulate_metrics(
        batch_metrics: dict[str, torch.Tensor],
        metric_totals: dict[str, float],
        metric_counts: dict[str, int],
    ) -> None:
        """Accumulate finite metric totals and sample counts."""
        for name, values in batch_metrics.items():
            finite = torch.isfinite(values)
            metric_totals[name] += values[finite].sum().item()
            metric_counts[name] += int(finite.sum().item())


__all__ = ["Trainer"]
