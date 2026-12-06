"""Preview mirror ROI geometry or evaluate frozen saliency checkpoints (E1-E4)."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from utils.mirror_roi import (read_roi, sha256, gaze_label, roi_mask,
                              choose_threshold, binary_metrics, pr_metrics)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False), encoding="utf-8")


def preview(args):
    config = read_roi(args.roi, require_confirmed=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = sorted(Path(args.root).rglob("sim_gaze_df.csv"))
    if not records:
        raise ValueError("No recording CSV files found.")
    selected = np.unique(np.linspace(0, len(records)-1, min(args.records, len(records))).astype(int))
    index = []
    for record_index in selected:
        rec = records[record_index].parent
        frames = sorted((rec / "rgb").glob("*.jpg"))
        if not frames:
            raise ValueError(f"Missing RGB frames: {rec}")
        for frame_index in sorted(set([0, len(frames)//2, len(frames)-1])):
            path = frames[frame_index]
            with Image.open(path) as raw:
                original_size = raw.size
                image = raw.convert("RGB")
            image.thumbnail((1600, 800))
            w, h = image.size
            draw = ImageDraw.Draw(image)
            for polygon in config["polygons"]:
                vertices = [(x*w, y*h) for x, y in polygon]
                draw.line(vertices + vertices[:1], fill="red", width=3)
            # Candidate centers are anchors only; they are NOT masks or labels.
            ow, oh = original_size
            for x, y in [(38, 486), (ow-1-38, 486)]:
                px, py = x/ow*w, y/oh*h
                draw.ellipse((px-4, py-4, px+4, py+4), fill="cyan")
            target = out / f"{record_index}_{path.stem}.png"
            image.save(target)
            index.append({"source": str(path.resolve()), "original_size": original_size,
                          "preview": str(target), "candidate_centers_only": not bool(config["polygons"])})
    write_json(out / "preview_index.json", {"roi": config, "roi_sha256": sha256(args.roi),
                                            "frames": index})
    print(f"Saved {len(index)} previews to {out}. Review boundaries before confirmed=true.")


def split_records(records):
    records = sorted(set(records))
    if len(records) < 2:
        raise ValueError("Need at least two records for calibration/evaluation separation.")
    shuffled = np.random.default_rng(123).permutation(records)
    half = len(records)//2
    return {str(rec): "calibration" if i < half else "evaluation"
            for i, rec in enumerate(shuffled)}


class StaticPriorPredictor:
    """Wraps a static prior tensor (E1 mean_saliency.pt) with a model-like interface."""

    def __init__(self, prior_tensor, device):
        import torch
        tensor = prior_tensor.detach().float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4 or tensor.shape[:2] != (1, 1):
            raise ValueError(f"Expected static prior shape (1, H, W) or (H, W), got {tuple(prior_tensor.shape)}")
        if not torch.isfinite(tensor).all() or (tensor < 0).any() or tensor.sum() <= 0:
            raise ValueError("Static prior tensor contains non-finite, negative, or zero-mass values.")
        self.prior = (tensor / tensor.sum()).to(device)

    def eval(self):
        return self

    def __call__(self, rgb):
        batch_size = rgb.shape[0]
        return self.prior.expand(batch_size, -1, -1, -1)


def load_eval_predictor(name, path, device):
    """Load either an E1 static prior tensor (.pt) or an E2/E3/E4 model checkpoint."""
    import torch
    from infer import load_model

    raw = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and any(
        k.startswith("backbone.patch_embed.proj") for k in raw.get("model", raw)
    ):
        from models.author_drivergaze360 import load_author_checkpoint
        saved = {
            "clip_step": 8, "frame_stride": 1, "skip_first": 30,
            "img_size": [224, 1120], "resize_mode": "stretch",
            "paper_protocol": True, "use_amp": device.type == "cuda",
        }
        return load_author_checkpoint(path, device), "author_video_swin", saved, "sigmoid"
    if isinstance(raw, torch.Tensor):
        predictor = StaticPriorPredictor(raw, device)
        saved = {
            "clip_step": 8,
            "frame_stride": 1,
            "skip_first": 30,
            "img_size": list(raw.shape[-2:]),
            "resize_mode": "stretch",
            "paper_protocol": True,
            "use_amp": False,
        }
        if saved["img_size"] != [224, 1120]:
            raise ValueError(f"{name}: static prior size {saved['img_size']} != [224, 1120]")
        return predictor, "mean_prior", saved, "static_prior"

    model, checkpoint, experiment, saved, output_type = load_model(path, device)
    required = {
        "clip_step": 8,
        "frame_stride": 1,
        "skip_first": 30,
        "img_size": [224, 1120],
        "resize_mode": "stretch",
        "paper_protocol": True,
    }
    allowed_experiments = {
        "baseline",
        "tsm",
        "temporal_mean_pool",
        "temporal_attn_pool",
        "tsm_attn_pool",
    }
    if (
        experiment not in allowed_experiments
        or output_type != "sigmoid"
        or any(saved.get(key) != value for key, value in required.items())
    ):
        raise ValueError(
            f"{name}: checkpoint does not match the fixed saliency protocol "
            f"(experiment={experiment}, output={output_type})."
        )
    model.eval()
    return model, experiment, saved, output_type


def summarize_saliency_subset(per_sample_metrics, subset_mask):
    """Aggregate KLD, CC, SIM, NSS over a boolean subset mask."""
    result = {}
    for key in ("KLD", "CC", "SIM", "NSS"):
        values = per_sample_metrics[key][subset_mask]
        finite = np.isfinite(values)
        result[key] = float(values[finite].mean()) if finite.any() else None
        result[f"{key}_count"] = int(finite.sum())
    result["sample_count"] = int(subset_mask.sum())
    return result


def evaluate(args):
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm.auto import tqdm
    from dataset.dataset import DG360LiteDataset, load_csv
    from utils.metrics import SaliencyMetrics

    roi = read_roi(args.roi)
    checkpoints = {}
    for item in args.checkpoints:
        name, sep, path = item.partition("=")
        if not sep or name in checkpoints or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Use unique safe names: E1=path/mean_saliency.pt E2=path/best.pt ...")
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        checkpoints[name] = Path(path)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Use a fresh output folder to preserve evidence: {out}")

    dataset = DG360LiteDataset(
        args.root,
        T=16,
        clip_step=8,
        frame_stride=1,
        skip_first=30,
        img_size=(224, 1120),
        resize_mode="stretch",
        gaze_source_size=(720, 6400),
        augment=False,
        paper_protocol=True,
    )
    record_names = [str(rec.relative_to(dataset.root)) for rec in dataset.data_paths]
    partitions = split_records(record_names)
    sizes = {}
    csv_hashes = {}
    for ri, rec in enumerate(dataset.data_paths):
        first = rec / "rgb" / f"{dataset.frame_ids[ri][0]:06d}.jpg"
        with Image.open(first) as image:
            raw_w, raw_h = image.size
        gaze_h, gaze_w = dataset._gaze_canvas(ri, (raw_h, raw_w))
        sizes[ri] = (gaze_w, gaze_h)
        if roi.get("reference_image_size") and list(sizes[ri]) != roi["reference_image_size"]:
            raise ValueError(f"ROI geometry differs from reviewed source size: {rec}: {sizes[ri]}")
        csv_hashes[record_names[ri]] = sha256(rec / "sim_gaze_df.csv")

    rows, excluded = [], []
    for sample_index, (ri, start) in enumerate(dataset.samples):
        ids = dataset.frame_ids[ri][start:start+16]
        row = {
            "sample_index": sample_index,
            "record": record_names[ri],
            "sample_id": f"{record_names[ri]}:{ids[0]}-{ids[-1]}",
            "first_frame": ids[0],
            "last_frame": ids[-1],
            "input_frame_ids": ids,
            "partition": partitions[record_names[ri]],
        }
        label = gaze_label(
            load_csv(str(dataset.data_paths[ri] / "sim_gaze_df.csv")),
            ids,
            sizes[ri],
            roi["polygons"],
        )
        if label is None:
            excluded.append({**row, "reason": "not_all_16_gaze_points_valid"})
        else:
            rows.append({**row, "label": label})

    out.mkdir(parents=True)
    manifest = {
        "root": str(dataset.root.resolve()),
        "seed": 123,
        "roi": roi,
        "roi_sha256": sha256(args.roi),
        "csv_sha256": csv_hashes,
        "implementation_sha256": {
            str(p.relative_to(Path(__file__).resolve().parents[1])): sha256(p)
            for p in [
                Path(__file__).resolve(),
                Path(__file__).resolve().parents[1] / "utils/mirror_roi.py",
            ]
        },
        "record_partitions": partitions,
        "samples": rows,
        "excluded": excluded,
        "protocol": {
            "T": 16,
            "clip_step": 8,
            "stride": 1,
            "skip_first": 30,
            "resize": "stretch",
            "img_size": [224, 1120],
            "label_window": "input frames only; all 16 gaze points valid",
        },
        "limitation": "Exploratory validation reused for checkpoint selection; not independent test or unseen-driver evidence.",
    }
    write_json(out / "manifest.json", manifest)

    for part in ("calibration", "evaluation"):
        labels = [r["label"] for r in rows if r["partition"] == part]
        if set(labels) != {0, 1}:
            write_json(
                out / "status.json",
                {
                    "status": "not_feasible",
                    "reason": f"{part} lacks both classes",
                    "labels": {"0": labels.count(0), "1": labels.count(1)},
                },
            )
            print(f"Not feasible: {part} lacks both classes. ROI unchanged; no inference started.")
            return

    mask_np = roi_mask(roi["polygons"], 224, 1120)
    if not mask_np.any() or mask_np.all():
        raise ValueError("ROI raster must cover some, but not all, output pixels.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose --device cpu.")

    selected_indices = [r["sample_index"] for r in rows]
    roi_tensor = torch.from_numpy(mask_np).to(device)
    saliency_metric_fn = SaliencyMetrics()

    # Load all predictors upfront so we can evaluate E1-E4 in a single dataset pass.
    predictors = {}
    for name, path in checkpoints.items():
        digest = sha256(path)
        model, experiment, saved, output_type = load_eval_predictor(name, path, device)
        amp = device.type == "cuda" and bool(saved.get("use_amp", False))
        predictors[name] = {
            "path": path,
            "digest": digest,
            "model": model,
            "experiment": experiment,
            "saved": saved,
            "output_type": output_type,
            "amp": amp,
            "scores": [],
            "saliency_metrics": {k: [] for k in ("KLD", "CC", "SIM", "NSS")},
        }

    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Evaluating {', '.join(predictors)}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            sal = batch["sal"].to(device, non_blocking=True)
            valid_mask = (batch["mask"].to(device, non_blocking=True) > 0)
            fixation = batch["fixation"].to(device, non_blocking=True)

            target_mass = sal.masked_fill(~valid_mask, 0.0).flatten(1).sum(dim=1)
            fix_mass = fixation.masked_fill(~valid_mask, 0.0).flatten(1).sum(dim=1)
            valid_sal_sample = (target_mass > 0) & (fix_mass > 0)

            for name, info in predictors.items():
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=info["amp"],
                ):
                    preds = info["model"](rgb)
                preds = preds.float().masked_fill(~valid_mask, 0.0)
                if not torch.isfinite(preds).all() or (preds < 0).any():
                    raise ValueError(f"{name}: Non-finite or negative saliency output.")
                pred_sums = preds.flatten(1).sum(dim=1)
                if (pred_sums <= 0).any():
                    raise ValueError(f"{name}: Zero-mass saliency output.")

                roi_sums = preds[:, 0][:, roi_tensor].sum(dim=1)
                batch_scores = (roi_sums / pred_sums).cpu().tolist()
                info["scores"].extend(float(s) for s in batch_scores)

                batch_metric_vals = saliency_metric_fn(
                    preds, sal, valid_mask, fixation=fixation
                )
                for key in ("KLD", "CC", "SIM", "NSS"):
                    vals = batch_metric_vals[key].detach().cpu().numpy().astype(float)
                    vals[~valid_sal_sample.cpu().numpy()] = np.nan
                    info["saliency_metrics"][key].extend(vals.tolist())

    calibration = np.array([r["partition"] == "calibration" for r in rows], dtype=bool)
    report = ~calibration
    labels = np.array([r["label"] for r in rows], dtype=int)

    summaries = {}
    for name, info in predictors.items():
        path = info["path"]
        if sha256(path) != info["digest"]:
            raise RuntimeError(f"{name}: Checkpoint changed during evaluation; rerun with a fixed checkpoint copy.")

        scores = np.array(info["scores"], dtype=float)
        sal_metrics_np = {
            k: np.array(v, dtype=float) for k, v in info["saliency_metrics"].items()
        }

        threshold = choose_threshold(labels[calibration], scores[calibration])
        eval_metrics = {
            **binary_metrics(labels[report], scores[report], threshold),
            **pr_metrics(labels[report], scores[report]),
        }
        all_val_binary = {
            **binary_metrics(labels, scores, threshold),
            **pr_metrics(labels, scores),
        }

        saliency_eval_split = {
            "all": summarize_saliency_subset(sal_metrics_np, report),
            "look_mirror": summarize_saliency_subset(sal_metrics_np, report & (labels == 1)),
            "not_look_mirror": summarize_saliency_subset(sal_metrics_np, report & (labels == 0)),
        }
        saliency_all_val = {
            "all": summarize_saliency_subset(sal_metrics_np, np.ones_like(labels, dtype=bool)),
            "look_mirror": summarize_saliency_subset(sal_metrics_np, labels == 1),
            "not_look_mirror": summarize_saliency_subset(sal_metrics_np, labels == 0),
        }

        baselines = {}
        for baseline, constant in (("always_outside", 0.0), ("always_mirror", 1.0)):
            constant_scores = np.full(int(report.sum()), constant)
            baselines[baseline] = {
                **binary_metrics(labels[report], constant_scores, 0.5),
                **pr_metrics(labels[report], constant_scores),
            }

        output_rows = []
        for idx, (row, score) in enumerate(zip(rows, scores)):
            pred = int(score >= threshold)
            outcome = ("TP" if pred else "FN") if row["label"] else ("FP" if pred else "TN")
            output_rows.append({
                **row,
                "score": float(score),
                "prediction": pred,
                "outcome": outcome,
                "KLD": float(sal_metrics_np["KLD"][idx]) if np.isfinite(sal_metrics_np["KLD"][idx]) else "",
                "CC": float(sal_metrics_np["CC"][idx]) if np.isfinite(sal_metrics_np["CC"][idx]) else "",
                "SIM": float(sal_metrics_np["SIM"][idx]) if np.isfinite(sal_metrics_np["SIM"][idx]) else "",
                "NSS": float(sal_metrics_np["NSS"][idx]) if np.isfinite(sal_metrics_np["NSS"][idx]) else "",
            })

        with (out / f"{name}_samples.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)

        summaries[name] = {
            "checkpoint": str(path.resolve()),
            "checkpoint_sha256": info["digest"],
            "experiment": info["experiment"],
            "checkpoint_args": info["saved"],
            "threshold": threshold,
            "calibration_count": int(calibration.sum()),
            "evaluation_count": int(report.sum()),
            "evaluation_look_mirror_count": int((report & (labels == 1)).sum()),
            "evaluation_not_look_mirror_count": int((report & (labels == 0)).sum()),
            "val_total_count": int(len(labels)),
            "val_look_mirror_count": int((labels == 1).sum()),
            "val_not_look_mirror_count": int((labels == 0).sum()),
            "metrics": eval_metrics,
            "all_val_binary_metrics": all_val_binary,
            "saliency_by_roi_eval_split": saliency_eval_split,
            "saliency_by_roi_all_val": saliency_all_val,
            "baselines": baselines,
        }

        examples = []
        for outcome in ("TP", "FP", "FN", "TN"):
            candidates = [
                r for r in output_rows
                if r["partition"] == "evaluation" and r["outcome"] == outcome
            ]
            # Predeclared order: first two by dataset order, not best-looking maps.
            for row in candidates[:2]:
                save_example(out, name, row, dataset, info["model"], device, info["amp"], roi)
                examples.append(row)
        write_json(out / f"{name}_examples.json", examples)
        write_json(out / "metrics.json", summaries)

    lines = [
        "# Mirror ROI & Saliency Evaluation (E1–E4 Validation)",
        "",
        manifest["limitation"],
        "",
        "## 1. Binary Mirror-ROI Detection (Evaluation Split: Look Mirror vs. Not Look Mirror)",
        "",
        "AP is average precision with grouped score ties; PR-AUC uses trapezoidal integration.",
        "",
        "| Model | Threshold | Look-Mirror Prec | Look-Mirror Rec | Look-Mirror F1 | AP | PR-AUC | Not-Mirror Prec (NPV) | Not-Mirror Rec (Spec) | Not-Mirror F1 | Bal Acc | Macro F1 | Mean Score (Mirror) | Mean Score (Not Mirror) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in summaries.items():
        m = summary["metrics"]
        ms_pos = f"{m['mean_score_look_mirror']:.4f}" if m["mean_score_look_mirror"] is not None else "N/A"
        ms_neg = f"{m['mean_score_not_look_mirror']:.4f}" if m["mean_score_not_look_mirror"] is not None else "N/A"
        lines.append(
            f"| {name} | {summary['threshold']:.6f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['ap']:.4f} | {m['pr_auc_trapezoid']:.4f} | "
            f"{m['not_mirror_precision']:.4f} | {m['not_mirror_recall']:.4f} | {m['not_mirror_f1']:.4f} | "
            f"{m['balanced_accuracy']:.4f} | {m['macro_f1']:.4f} | {ms_pos} | {ms_neg} |"
        )
    for baseline, bm in next(iter(summaries.values()))["baselines"].items():
        lines.append(
            f"| baseline/{baseline} | 0.500000 | {bm['precision']:.4f} | {bm['recall']:.4f} | "
            f"{bm['f1']:.4f} | {bm['ap']:.4f} | {bm['pr_auc_trapezoid']:.4f} | "
            f"{bm['not_mirror_precision']:.4f} | {bm['not_mirror_recall']:.4f} | {bm['not_mirror_f1']:.4f} | "
            f"{bm['balanced_accuracy']:.4f} | {bm['macro_f1']:.4f} | "
            f"{bm['mean_score_look_mirror']:.4f} | {bm['mean_score_not_look_mirror']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Saliency Metrics by Subset (Full Validation Set: Look Mirror vs. Not Look Mirror)",
        "",
        "| Model | Subset | Samples | KLD ↓ | CC ↑ | SIM ↑ | NSS ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, summary in summaries.items():
        for subset_key, subset_label in (
            ("look_mirror", "Look Mirror (y=1)"),
            ("not_look_mirror", "Not Look Mirror (y=0)"),
            ("all", "All Validation"),
        ):
            sm = summary["saliency_by_roi_all_val"][subset_key]
            kld_s = f"{sm['KLD']:.4f}" if sm["KLD"] is not None else "N/A"
            cc_s = f"{sm['CC']:.4f}" if sm["CC"] is not None else "N/A"
            sim_s = f"{sm['SIM']:.4f}" if sm["SIM"] is not None else "N/A"
            nss_s = f"{sm['NSS']:.4f}" if sm["NSS"] is not None else "N/A"
            lines.append(
                f"| {name} | {subset_label} | {sm['sample_count']} | {kld_s} | {cc_s} | {sim_s} | {nss_s} |"
            )

    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "status.json", {"status": "complete", "models": list(summaries)})


def save_example(out, name, row, dataset, model, device, amp, roi):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    batch = dataset[row["sample_index"]]
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        prediction = model(batch["rgb"].unsqueeze(0).to(device))[0, 0].float().cpu().numpy()
    rgb = batch["rgb"][-1].numpy().transpose(1, 2, 0)
    rgb = np.clip(rgb*np.array([.229, .224, .225])+np.array([.485, .456, .406]), 0, 1)
    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    for ax, image, title in zip(axes, [rgb, batch["sal"][0].numpy(), prediction],
                                ["Final RGB frame", "Dataset saliency (not the binary gaze label)", "Predicted saliency"]):
        ax.imshow(image, cmap="magma" if image.ndim == 2 else None)
        for polygon in roi["polygons"]:
            points = np.asarray(polygon + polygon[:1]) * np.array([1120, 224])
            ax.plot(points[:, 0], points[:, 1], color="cyan")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{name} {row['outcome']} | label={row['label']} score={row['score']:.5f} | {row['sample_id']}")
    fig.tight_layout()
    fig.savefig(out / f"{name}_{row['outcome']}_{row['sample_index']}.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("preview", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--root", required=True)
        p.add_argument("--roi", default="configs/mirror_roi.json")
        p.add_argument("--out", required=True)
        if command == "preview":
            p.add_argument("--records", type=int, default=6)
        else:
            p.add_argument("--checkpoints", nargs="+", required=True)
            p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--num-workers", type=int, choices=[0, 1, 2, 4], default=2)
    args = parser.parse_args()
    (preview if args.command == "preview" else evaluate)(args)


if __name__ == "__main__":
    main()
