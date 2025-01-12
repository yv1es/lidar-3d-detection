import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import RoiDataset, collate_rois
from .evaluate import evaluate, recall
from .kitti import write_detections, read_objects
from .losses import RefinementLoss
from .model import RefinementNet
from .postprocess import final_detections
from .proposals import JitteredProposals
from .targets import decode_residuals


def load_config(path, overrides=()):
    config = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        config[section][name] = yaml.safe_load(value)
    return config


def make_loader(dataset, batch_frames, workers, shuffle):
    return DataLoader(dataset, batch_size=batch_frames, shuffle=shuffle, num_workers=workers,
                      collate_fn=collate_rois, persistent_workers=False)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, log_every=20):
    model.train()
    totals, steps = {"loss": 0.0, "reg": 0.0, "cls": 0.0}, 0
    for step, batch in enumerate(loader):
        inputs = batch["inputs"].to(device)
        residuals, logits = model(inputs)
        loss, parts = criterion(residuals, logits, batch["targets"].to(device), batch["iou"].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        scheduler.step()
        totals["loss"] += loss.item()
        totals["reg"] += parts["reg"].item()
        totals["cls"] += parts["cls"].item()
        steps += 1
        if log_every and step % log_every == 0:
            print(f"  step {step:5d}  loss {loss.item():.4f}  reg {parts['reg']:.4f}  cls {parts['cls']:.4f}", flush=True)
    return {k: v / max(steps, 1) for k, v in totals.items()}


@torch.no_grad()
def predict(model, loader, device, eval_cfg, output_dir=None):
    """Run the refinement stage on every frame; returns {frame_id: (boxes, scores)}."""
    model.eval()
    kitti = loader.dataset.kitti
    detections, proposal_recalls, refined_recalls = {}, [], []
    for batch in loader:
        residuals, logits = model(batch["inputs"].to(device))
        residuals, logits = residuals.cpu().numpy(), logits.cpu().numpy()
        for i, frame_id in enumerate(batch["frame_ids"]):
            rows = (batch["frame_index"] == i).numpy()
            proposals = batch["proposals"][rows].numpy()
            boxes, scores = final_detections(proposals, residuals[rows], logits[rows],
                                             eval_cfg["score_threshold"], eval_cfg["nms_threshold"])
            detections[frame_id] = (boxes, scores)
            gt = kitti.objects(frame_id).of_class(loader.dataset.class_name).boxes
            if len(gt):
                proposal_recalls.append(recall(proposals, gt, eval_cfg["recall_iou"]))
                refined_recalls.append(recall(decode_residuals(proposals, residuals[rows]), gt, eval_cfg["recall_iou"]))
            if output_dir is not None:
                write_detections(Path(output_dir) / f"{frame_id}.txt", boxes, scores,
                                 kitti.calib(frame_id), kitti.image_shape(frame_id))
    stats = {"proposal_recall": float(np.mean(proposal_recalls)) if proposal_recalls else float("nan"),
             "refined_recall": float(np.mean(refined_recalls)) if refined_recalls else float("nan")}
    return detections, stats


def run_evaluation(model, loader, device, eval_cfg, output_dir):
    _, stats = predict(model, loader, device, eval_cfg, output_dir)
    kitti = loader.dataset.kitti
    gts = [kitti.objects(f) for f in kitti.frame_ids]
    dets = [read_objects(Path(output_dir) / f"{f}.txt") for f in kitti.frame_ids]
    stats.update(evaluate(gts, dets, loader.dataset.class_name, eval_cfg["ap_iou"]))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the proposal refinement stage on KITTI.")
    parser.add_argument("--config", default="configs/refine.yaml")
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (smoke runs)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. data.root=/data/kitti")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    data_cfg, train_cfg, eval_cfg = config["data"], config["train"], config["eval"]

    root = Path(data_cfg["root"])
    if not (root / "velodyne").is_dir():
        raise SystemExit(
            f"KITTI object data not found at '{root}'. Expected velodyne/, label_2/, calib/, image_2/ "
            f"(and optionally ImageSets/ and proposals/). Point to it with data.root=/path/to/kitti/training"
        )
    train_set = RoiDataset(root, data_cfg["train_split"], data_cfg, train=True)
    val_set = RoiDataset(root, data_cfg["val_split"], data_cfg, train=False)
    if isinstance(val_set.proposals, JitteredProposals):
        print("warning: no proposal_dir found, using label-jittered proposals; validation AP is optimistic")

    device = torch.device(args.device)
    model = RefinementNet.from_config(config["model"]).to(device)
    criterion = RefinementLoss(**config["loss"]).to(device)
    train_loader = make_loader(train_set, train_cfg["batch_frames"], train_cfg["workers"], shuffle=True)
    val_loader = make_loader(val_set, 1, train_cfg["workers"], shuffle=False)

    steps_per_epoch = len(train_loader) if args.max_steps is None else min(args.max_steps, len(train_loader))
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=train_cfg["lr"], total_steps=max(steps_per_epoch * train_cfg["epochs"], 2), pct_start=0.1
    )
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"{len(train_set)} train / {len(val_set)} val frames, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, device {device}")

    for epoch in range(train_cfg["epochs"]):
        train_set.epoch = epoch
        start = time.time()
        loader = train_loader
        if args.max_steps is not None:
            loader = [b for _, b in zip(range(args.max_steps), train_loader)]
        losses = train_one_epoch(model, loader, criterion, optimizer, scheduler, device)
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, output_dir / "last.pt")
        line = f"epoch {epoch:3d}  {time.time() - start:6.1f}s  " + "  ".join(f"{k} {v:.4f}" for k, v in losses.items())
        if (epoch + 1) % train_cfg["eval_every"] == 0 or epoch + 1 == train_cfg["epochs"]:
            stats = run_evaluation(model, val_loader, device, eval_cfg, output_dir / "val_detections")
            line += "  " + "  ".join(f"{k} {v:.3f}" for k, v in stats.items())
            with open(output_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch, **losses, **stats}) + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
