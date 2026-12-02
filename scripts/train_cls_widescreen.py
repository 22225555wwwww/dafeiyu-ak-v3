#!/usr/bin/env python3
"""Train a full-frame 16:9 (224x384) YOLO11s-cls on MPS and export OpenVINO FP16/INT8."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil
import tarfile
from typing import Any

import cv2
import nncf
import numpy as np
import openvino as ov
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_H = 224
TARGET_W = 384


def _load_split(split_dir: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir() and any(d.glob("*.jpg")))
    cls_to_idx = {name: i for i, name in enumerate(classes)}
    samples: list[tuple[Path, int]] = []
    for cls_name in classes:
        for img_p in sorted((split_dir / cls_name).glob("*.jpg")):
            if img_p.name.endswith("_cls_mirror.jpg"):
                continue
            samples.append((img_p, cls_to_idx[cls_name]))
    return classes, samples


def _preprocess_val_bgr(bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(bgr[:, :, :3], (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))


def _augment_train_bgr(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    img = bgr[:, :, :3]
    h, w = img.shape[:2]
    # Gentle aspect-locked 16:9 zoom [0.95, 1.0] preserving corner buttons & edge stars.
    if rng.random() < 0.60 and h > 32 and w > 32:
        scale = rng.uniform(0.95, 1.0)
        ch = max(32, int(round(h * scale)))
        cw = max(32, int(round(w * scale)))
        y0 = rng.randint(0, max(0, h - ch))
        x0 = rng.randint(0, max(0, w - cw))
        img = img[y0 : y0 + ch, x0 : x0 + cw]

    resized = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

    # Mild brightness/contrast & saturation jitter (no cutout, no flips).
    if rng.random() < 0.60:
        alpha = rng.uniform(0.90, 1.10)
        beta = rng.uniform(-10.0, 10.0)
        resized = np.clip(resized.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.90, 1.10), 0, 255)
        resized = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))


class _UIDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], *, train: bool, seed: int = 42) -> None:
        self.train = train
        self.rng = random.Random(seed)
        self.items: list[tuple[np.ndarray, int]] = []
        for path, label in samples:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                self.items.append((bgr, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        bgr, label = self.items[idx]
        arr = _augment_train_bgr(bgr, self.rng) if self.train else _preprocess_val_bgr(bgr)
        return torch.from_numpy(arr), label


def _write_metadata_yaml(dst_dir: Path, names: dict[int, str], imgsz: tuple[int, int]) -> None:
    lines = [
        "imgsz:",
        f"- {imgsz[0]}",
        f"- {imgsz[1]}",
        "names:",
    ]
    for idx, cls_name in sorted(names.items()):
        lines.append(f"  {idx}: {cls_name}")
    (dst_dir / "metadata.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train clean 224x384 1x1 YOLO11s-cls for ak_ui_v3")
    parser.add_argument("--export-dir", type=Path, default=REPO_ROOT / "datasets" / "export")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs" / "ak_ui_v3")
    parser.add_argument("--out-tar", type=Path, default=REPO_ROOT / "models" / "ak_ui_v3_openvino.tar.gz")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--export-only", action="store_true", help="Skip training and export existing best.pt")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    cls_root = args.export_dir.resolve() / "cls"
    train_classes, train_samples = _load_split(cls_root / "train")
    val_classes, val_samples = _load_split(cls_root / "val")
    assert train_classes == val_classes and len(train_classes) > 0, (
        f"Class parity mismatch: {train_classes} vs {val_classes}"
    )
    assert not ({p.name for p, _ in train_samples} & {p.name for p, _ in val_samples}), (
        "Duplicate filenames found between train and val!"
    )

    num_classes = len(train_classes)
    names_map = {i: c for i, c in enumerate(train_classes)}
    print(f"[cls-wide] classes={num_classes} | train={len(train_samples)} | val={len(val_samples)} | sz=({TARGET_H},{TARGET_W})", flush=True)

    train_ds = _UIDataset(train_samples, train=True, seed=42)
    val_ds = _UIDataset(val_samples, train=False, seed=42)

    label_counts = Counter(lbl for _, lbl in train_samples)
    sample_weights = [1.0 / math.sqrt(max(1, label_counts[lbl])) for _, lbl in train_samples]
    epoch_samples = max(len(train_samples), 320)
    sampler = WeightedRandomSampler(sample_weights, num_samples=epoch_samples, replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    yolo_wrapper = YOLO("yolo11s-cls.pt")
    model = yolo_wrapper.model
    head = model.model[-1]
    in_features = int(head.linear.in_features)
    head.drop = nn.Dropout(p=0.25)
    head.linear = nn.Linear(in_features, num_classes)
    model.nc = num_classes
    model.names = names_map

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    head_params = list(head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 5e-4},
            {"params": head_params, "lr": 1.5e-3},
        ],
        weight_decay=2e-2,
    )

    warmup_epochs = 5

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    save_dir = args.runs_dir.resolve() / "ak_cls_v3_wide"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_pt = save_dir / "best.pt"
    best_score = (-1.0, -1e9)
    best_metrics = {"top1": 0.0, "top5": 0.0, "val_loss": 999.0, "epoch": 0}

    if not args.export_only:
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            tr_n = 0
            for x, y in train_loader:
                x = x.to(device, dtype=torch.float32)
                y = y.to(device, dtype=torch.long)
                optimizer.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[-1]
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                tr_loss += float(loss.item()) * x.size(0)
                tr_n += x.size(0)
            scheduler.step()

            model.eval()
            va_loss = 0.0
            va_n = 0
            top1_ok = 0
            top5_ok = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device, dtype=torch.float32)
                    y = y.to(device, dtype=torch.long)
                    out = model(x)
                    logits = out[1] if isinstance(out, tuple) else out
                    loss = criterion(logits, y)
                    va_loss += float(loss.item()) * x.size(0)
                    va_n += x.size(0)
                    preds = logits.argsort(dim=1, descending=True)
                    top1_ok += int((preds[:, 0] == y).sum().item())
                    k5 = min(5, num_classes)
                    top5_ok += int(sum(int(y[i].item()) in preds[i, :k5].tolist() for i in range(y.size(0))))

            top1 = top1_ok / max(1, va_n)
            top5 = top5_ok / max(1, va_n)
            avg_va_loss = va_loss / max(1, va_n)
            avg_tr_loss = tr_loss / max(1, tr_n)
            score = (round(top1, 6), -avg_va_loss)
            if score > best_score:
                best_score = score
                best_metrics = {"top1": top1, "top5": top5, "val_loss": avg_va_loss, "epoch": ep}
                torch.save(
                    {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "names": names_map},
                    best_pt,
                )
            if ep % 5 == 0 or ep == 1 or ep == args.epochs or score == best_score:
                print(
                    f"Epoch {ep:02d}/{args.epochs} | tr_loss={avg_tr_loss:.4f} | va_loss={avg_va_loss:.4f} "
                    f"| top1={top1:.4f} ({top1_ok}/{va_n}) | top5={top5:.4f} | best={best_metrics['top1']:.4f}@ep{best_metrics['epoch']}",
                    flush=True,
                )

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.cpu()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if args.export_only:
        with torch.no_grad():
            pt_top1_ok = 0
            pt_top5_ok = 0
            for x, y in val_loader:
                out = model(x)
                logits = out[1] if isinstance(out, tuple) else out
                preds = logits.argsort(dim=1, descending=True)
                pt_top1_ok += int((preds[:, 0] == y).sum().item())
                k5 = min(5, num_classes)
                pt_top5_ok += int(sum(int(y[i].item()) in preds[i, :k5].tolist() for i in range(y.size(0))))
            best_metrics["top1"] = pt_top1_ok / max(1, len(val_ds))
            best_metrics["top5"] = pt_top5_ok / max(1, len(val_ds))
    # Ultralytics Classify with head.export=True directly emits single-softmax probabilities x.softmax(1).
    head = model.model[-1]
    head.export = True

    dummy = torch.randn(1, 3, TARGET_H, TARGET_W, dtype=torch.float32)

    bundle_stage = args.runs_dir.resolve() / "bundle"
    bundle_stage.mkdir(parents=True, exist_ok=True)
    fp16_dir = bundle_stage / "cls_fp16_openvino"
    int8_dir = bundle_stage / "cls_int8_openvino"
    for d in (fp16_dir, int8_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    ov_model = ov.convert_model(model, example_input=dummy)
    ov.save_model(ov_model, str(fp16_dir / "best.xml"), compress_to_fp16=True)
    _write_metadata_yaml(fp16_dir, names_map, (TARGET_H, TARGET_W))
    print(f"[cls-wide] exported FP16 OpenVINO -> {fp16_dir}", flush=True)

    core = ov.Core()
    compiled_fp16 = core.compile_model(str(fp16_dir / "best.xml"), "CPU")
    req_fp16 = compiled_fp16.create_infer_request()
    max_diff = 0.0
    ov_top1_ok = 0
    max_probs: list[float] = []
    for x, y in val_loader:
        for i in range(x.size(0)):
            xi = x[i : i + 1]
            with torch.no_grad():
                pt_prob = model(xi).numpy().reshape(-1)
            req_fp16.infer({0: xi.numpy()})
            ov_prob = np.array(req_fp16.get_output_tensor(0).data).reshape(-1)
            assert abs(float(ov_prob.sum()) - 1.0) < 1e-3, f"Sum check failed: {ov_prob.sum()}"
            max_diff = max(max_diff, float(np.abs(pt_prob - ov_prob).max()))
            max_probs.append(float(ov_prob.max()))
            if int(np.argmax(ov_prob)) == int(y[i].item()):
                ov_top1_ok += 1
    mean_max_prob = float(np.mean(max_probs))
    print(
        f"[cls-wide] FP16 parity: top1={ov_top1_ok}/{len(val_ds)} ({ov_top1_ok/len(val_ds):.4f}), "
        f"max_prob_diff={max_diff:.6f}, mean_max_prob={mean_max_prob:.4f}",
        flush=True,
    )
    assert max_diff < 0.05, f"PyTorch vs OpenVINO prob diff too large: {max_diff}"
    assert ov_top1_ok >= int(round(best_metrics["top1"] * len(val_ds))), (
        f"OpenVINO FP16 top1 dropped ({ov_top1_ok}/{len(val_ds)}) below PyTorch ({best_metrics['top1']:.4f})"
    )
    assert mean_max_prob > 0.65, f"Double-softmax/low-confidence regression detected: {mean_max_prob}"

    cls_int8_ok = False
    try:
        calib_tensors: list[np.ndarray] = []
        for p, _ in train_samples + val_samples:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                calib_tensors.append(_preprocess_val_bgr(bgr)[None, ...])
        calib_ds = nncf.Dataset(calib_tensors)
        q_model = nncf.quantize(
            ov_model,
            calib_ds,
            preset=nncf.QuantizationPreset.MIXED,
            subset_size=min(len(calib_tensors), 300),
        )
        ov.save_model(q_model, str(int8_dir / "best.xml"))
        _write_metadata_yaml(int8_dir, names_map, (TARGET_H, TARGET_W))
        cls_int8_ok = True
        print(f"[cls-wide] exported NNCF INT8 OpenVINO -> {int8_dir}", flush=True)
    except Exception as exc:
        shutil.rmtree(int8_dir, ignore_errors=True)
        print(f"[WARN] CLS INT8 quantization failed: {exc}", flush=True)

    shutil.copy2(args.export_dir.resolve() / "ontology.json", bundle_stage / "ontology.json")
    metrics_p = bundle_stage / "eval_metrics.json"
    metrics: dict[str, Any] = json.loads(metrics_p.read_text(encoding="utf-8")) if metrics_p.is_file() else {}
    metrics.update(
        {
            "model_version": "ak_ui_v3",
            "ontology_version": str(metrics.get("ontology_version", "v1.2")),
            "cls_arch": "yolo11s-cls-224x384",
            "cls_imgsz": [TARGET_H, TARGET_W],
            "cls_train_count": len(train_samples),
            "cls_val_count": len(val_samples),
            "cls_classes_count": num_classes,
            "cls_top1": round(float(best_metrics["top1"]), 6),
            "cls_top5": round(float(best_metrics["top5"]), 6),
            "cls_int8_exported": bool(cls_int8_ok),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    metrics_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    args.out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out_tar, "w:gz") as tf:
        tf.add(bundle_stage, arcname="ak_ui_v1")

    print("[cls-wide] updated eval_metrics.json:", json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
