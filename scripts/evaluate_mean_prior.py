"""Evaluate E1 using the same CLI configuration and validation filter as training."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.dataset import DG360LiteDataset, resize_image
from main import parse_args
from models.model_factory import EXPERIMENTS
from train import Trainer
from utils.losses import SaliencyLoss
from utils.metrics import SaliencyMetrics


def evaluate_mean_prior(args):
    if args.frame_stride != 1 or not args.paper_protocol:
        raise ValueError("E1–E4 alignment requires frame_stride=1 and paper_protocol=True")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch_size or num_workers")
    output = Path(args.save_dir) / "E1-mean-prior"
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}; choose a new save_dir")

    def make_dataset(root, experiment):
        spec = EXPERIMENTS[experiment]
        return DG360LiteDataset(
            root=Path(root), T=spec["input_frames"],
            target_offset=spec["target_offset"], frame_stride=args.frame_stride,
            clip_step=args.clip_step, skip_first=args.skip_first,
            img_size=tuple(args.img_size), resize_mode=args.resize_mode,
            paper_protocol=args.paper_protocol,
            gaze_source_size=args.gaze_source_size, augment=False,
        )

    train_ds = make_dataset(args.train_path, "tsm_attn_pool")
    val_ds = make_dataset(args.val_path, "baseline")
    temporal = make_dataset(args.val_path, "tsm_attn_pool")
    if not (
        val_ds.samples == temporal.samples
        and val_ds.frame_ids == temporal.frame_ids
        and val_ds.data_paths == temporal.data_paths
        and val_ds.target_offset + val_ds.T - 1
        == temporal.target_offset + temporal.T - 1
    ):
        raise ValueError("Validation targets/fixation windows are not aligned")
    del temporal

    # Use the training preprocessing unchanged; zero maps have no probability mass.
    # Read only saliency rather than decoding all 16 RGB frames for each sample.
    running = torch.zeros((1, *args.img_size), dtype=torch.float64)
    skipped = []
    valid_train = 0
    for index, (recording, start) in enumerate(tqdm(train_ds.samples, desc="E1 train prior")):
        position = start + train_ds.target_offset + (train_ds.T - 1) * train_ds.stride
        frame = train_ds.frame_ids[recording][position]
        saliency = train_ds.gt_tf(resize_image(
            train_ds._read(recording, frame, "saliency"),
            train_ds.img_size, train_ds.resize_mode,
        ))
        if not torch.isfinite(saliency).all() or (saliency < 0).any():
            raise ValueError(f"Invalid saliency: {train_ds.data_paths[recording]}, frame {frame:06d}")
        mass = saliency.double().sum()
        if mass == 0:
            skipped.append(dict(sample_idx=index,
                                recording=str(train_ds.data_paths[recording]), frame_id=frame))
            continue
        running += saliency.double() / mass
        valid_train += 1
    if valid_train == 0:
        raise RuntimeError("No non-empty training targets")
    prior = (running / valid_train).float()
    prior /= prior.sum()
    prior_cpu = prior.clone()
    print(f"Prior: {valid_train}/{len(train_ds)} samples; skipped {len(skipped)} empty targets")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = prior.to(device)
    context = SimpleNamespace(device=device, args=args)
    criterion = SaliencyLoss(
        profile=args.loss_profile, lambda_sal=args.w_sal,
        lambda_kld=args.w_kld, lambda_cc=args.w_cc,
        lambda_mse=args.w_mse, lambda_nss=args.w_nss,
    )
    metrics = SaliencyMetrics()
    totals = {key: 0.0 for key in ("KLD", "CC", "SIM", "NSS")}
    counts = {key: 0 for key in totals}
    loss_sum = 0.0
    retained = empty_sal = empty_fix = 0
    loader = DataLoader(val_ds, batch_size=args.batch_size,
                        num_workers=args.num_workers, shuffle=False,
                        pin_memory=device.type == "cuda")
    with torch.inference_mode():
        for batch in tqdm(loader, desc="E1 validation"):
            raw_target = batch["sal"]
            if not torch.isfinite(raw_target).all() or (raw_target < 0).any():
                raise ValueError("Validation contains non-finite or negative saliency")
            rgb, target, mask, fixation, _, missing = Trainer._valid_samples(context, batch)
            del rgb
            empty_sal += context._last_filter_counts["empty_saliency"]
            empty_fix += missing
            size = len(target)
            if not size:
                continue
            prediction = prior.unsqueeze(0).expand(size, -1, -1, -1).masked_fill(~mask, 0)
            loss = criterion(prediction, target, mask, fixation=fixation)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite E1 validation loss")
            loss_sum += loss.item() * size
            retained += size
            for key, values in metrics(prediction, target, mask, fixation=fixation).items():
                finite = torch.isfinite(values)
                totals[key] += values[finite].sum().item()
                counts[key] += int(finite.sum().item())
    if not retained:
        raise RuntimeError("No valid validation samples")
    result = dict(
        run="E1-mean-prior", val_loss=loss_sum / retained,
        candidate_samples=len(val_ds), samples=retained,
        empty_saliency=empty_sal, empty_fixation=empty_fix,
        prior_candidate_samples=len(train_ds), prior_valid_samples=valid_train,
        prior_empty_samples=len(skipped),
        metrics={key: totals[key] / counts[key] if counts[key] else None for key in totals},
        metric_counts=counts, config=vars(args),
    )
    serialized = json.dumps(result, indent=2, allow_nan=False, default=str)
    output.mkdir(parents=True, exist_ok=False)
    torch.save(prior_cpu, output / "mean_saliency.pt")
    (output / "evaluation.json").write_text(serialized, encoding="utf-8")
    (output / "empty_train_targets.json").write_text(
        json.dumps(skipped, indent=2), encoding="utf-8")
    print(serialized)
    return result


if __name__ == "__main__":
    evaluate_mean_prior(parse_args())
