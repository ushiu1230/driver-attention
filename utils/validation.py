"""Training configuration checks shared by the CLI and Trainer."""

from __future__ import annotations

from argparse import Namespace


def validate_training_args(args: Namespace) -> None:
    """Reject invalid training settings.

    The CLI calls this before seeding or creating outputs, and ``Trainer``
    calls it again for namespaces built without the CLI. Options that
    ``Trainer`` treats as optional fall back to its defaults here.

    Args:
        args: Training configuration to check; it is not modified.

    Raises:
        ValueError: A setting is out of range or settings conflict.
    """
    if args.num_epochs < 1:
        raise ValueError("--num-epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if getattr(args, "prefetch_factor", 1) < 1:
        raise ValueError("--prefetch-factor must be positive")
    if (
        getattr(args, "freeze_backbone_stages", 0) < 0
        or getattr(args, "backbone_lr_scale", 1.0) <= 0
    ):
        raise ValueError(
            "freeze stages must be non-negative and backbone LR scale positive"
        )
    if args.early_stopping_patience < 1:
        raise ValueError("--early-stopping-patience must be positive")
    if (
        getattr(args, "lr_drop_epoch", 0) < 0
        or not 0 < getattr(args, "lr_drop_factor", 0.1) < 1
    ):
        raise ValueError(
            (
                "lr-drop-epoch must be non-negative "
                "and lr-drop-factor between 0 and 1"
            )
        )
    if args.resume and args.init_weights:
        raise ValueError("--resume and --init-weights cannot be used together")
    if args.clip_step < 1 or args.frame_stride < 1:
        raise ValueError("--clip-step and --frame-stride must be positive")
    if args.log_interval < 1:
        raise ValueError("--log-interval must be positive")
    if (
        args.w_sal <= 0
        or args.w_kld < 0
        or args.w_cc < 0
        or args.w_mse < 0
        or args.w_nss < 0
        or args.w_kld + args.w_cc + args.w_mse + args.w_nss == 0
    ):
        raise ValueError(
            "Loss weights must be valid, w-sal must be positive, and at least "
            "one objective weight must be positive"
        )
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip < 0:
        raise ValueError(
            (
                "Learning rate must be positive; "
                "other optimizer values non-negative"
            )
        )
    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1)")
