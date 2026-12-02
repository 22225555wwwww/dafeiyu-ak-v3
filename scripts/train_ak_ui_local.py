#!/usr/bin/env python3
"""Train YOLO11n-cls + YOLO11s on Apple Silicon MPS and export OpenVINO FP16/INT8 bundles."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def _stage_openvino_export(exported_dir: Any, dst_dir: Path) -> Path:
    src = Path(str(exported_dir)).resolve()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src, dst_dir)
    shutil.rmtree(src, ignore_errors=True)
    if not (dst_dir / "best.xml").is_file():
        xmls = sorted(dst_dir.glob("*.xml"))
        bins = sorted(dst_dir.glob("*.bin"))
        if xmls and bins:
            xmls[0].rename(dst_dir / "best.xml")
            bins[0].rename(dst_dir / "best.bin")
    assert (dst_dir / "best.xml").is_file() and (dst_dir / "best.bin").is_file(), (
        f"OpenVINO export missing best.xml/best.bin in {dst_dir}: {[p.name for p in dst_dir.iterdir()]}"
    )
    print(f"[train] staged {dst_dir.name} <- {[p.name for p in sorted(dst_dir.iterdir())]}", flush=True)
    return dst_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ak_ui_v3 locally on MPS and export OpenVINO")
    parser.add_argument("--export-dir", type=Path, default=REPO_ROOT / "datasets" / "export")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs" / "ak_ui_v3")
    parser.add_argument("--out-tar", type=Path, default=REPO_ROOT / "models" / "ak_ui_v3_openvino.tar.gz")
    parser.add_argument("--cls-epochs", type=int, default=70)
    parser.add_argument("--det-epochs", type=int, default=120)
    args = parser.parse_args()

    export_dir = args.export_dir.resolve()
    runs_dir = args.runs_dir.resolve()
    bundle_stage = runs_dir / "bundle"
    bundle_stage.mkdir(parents=True, exist_ok=True)

    train_cls = sorted(p.name for p in (export_dir / "cls" / "train").iterdir() if p.is_dir() and any(p.iterdir()))
    val_cls = sorted(p.name for p in (export_dir / "cls" / "val").iterdir() if p.is_dir() and any(p.iterdir()))
    assert train_cls == val_cls and len(train_cls) > 0, (
        f"cls train/val parity mismatch: {train_cls} vs {val_cls}"
    )
    yaml_src = export_dir / "det" / "data.yaml"
    assert yaml_src.is_file(), f"Missing det/data.yaml in {export_dir}"
    ontology = json.loads((export_dir / "ontology.json").read_text(encoding="utf-8"))

    yaml_abs = runs_dir / "det_data.yaml"
    yaml_txt = yaml_src.read_text(encoding="utf-8")
    if "path: ." in yaml_txt:
        yaml_txt = yaml_txt.replace("path: .", f"path: {export_dir / 'det'}", 1)
    yaml_abs.write_text(yaml_txt, encoding="utf-8")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[train] device={device} | active_cls={len(train_cls)} | counts={ontology.get('counts')}", flush=True)

    # 1. YOLO11n-cls
    cls_model = YOLO("yolo11n-cls.pt")
    cls_model.train(
        data=str(export_dir / "cls"),
        epochs=args.cls_epochs,
        imgsz=256,
        batch=16,
        patience=25,
        device=device,
        amp=False,
        workers=0,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        auto_augment=None,
        scale=0.15,
        translate=0.05,
        project=str(runs_dir),
        name="ak_cls_v3",
        exist_ok=True,
    )
    cls_best = YOLO(str(runs_dir / "ak_cls_v3" / "weights" / "best.pt"))
    cls_metrics = cls_best.val(data=str(export_dir / "cls"), device="cpu", workers=0)

    cls_fp16_raw = cls_best.export(format="openvino", half=True, imgsz=256, device="cpu")
    _stage_openvino_export(cls_fp16_raw, bundle_stage / "cls_fp16_openvino")

    cls_int8_ok = False
    try:
        cls_int8_raw = cls_best.export(format="openvino", int8=True, data=str(export_dir / "cls"), imgsz=256, device="cpu")
        _stage_openvino_export(cls_int8_raw, bundle_stage / "cls_int8_openvino")
        cls_int8_ok = True
    except Exception as exc:
        print(f"[WARN] CLS INT8 quantization skipped (FP16 still exported): {exc}", flush=True)

    # 2. YOLO11s detection
    det_model = YOLO("yolo11s.pt")
    det_model.train(
        data=str(yaml_abs),
        epochs=args.det_epochs,
        imgsz=640,
        rect=True,
        batch=8,
        patience=30,
        device=device,
        amp=False,
        workers=0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        perspective=0.0,
        project=str(runs_dir),
        name="ak_det_v3",
        exist_ok=True,
    )
    det_best = YOLO(str(runs_dir / "ak_det_v3" / "weights" / "best.pt"))
    det_metrics = det_best.val(data=str(yaml_abs), imgsz=640, rect=True, device="cpu", workers=0)

    det_fp16_raw = det_best.export(format="openvino", half=True, imgsz=(384, 640), device="cpu")
    _stage_openvino_export(det_fp16_raw, bundle_stage / "det_fp16_openvino")

    det_int8_ok = False
    try:
        det_int8_raw = det_best.export(format="openvino", int8=True, data=str(yaml_abs), imgsz=(384, 640), device="cpu")
        _stage_openvino_export(det_int8_raw, bundle_stage / "det_int8_openvino")
        det_int8_ok = True
    except Exception as exc:
        print(f"[WARN] DET INT8 quantization skipped (FP16 still exported): {exc}", flush=True)

    shutil.copy2(export_dir / "ontology.json", bundle_stage / "ontology.json")
    metrics_report = {
        "model_version": "ak_ui_v3",
        "ontology_version": str(ontology.get("ontology_version", "v1.2")),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "dataset_counts": dict(ontology.get("counts") or {}),
        "cls_top1": float(getattr(cls_metrics, "top1", 0.0) or 0.0),
        "cls_top5": float(getattr(cls_metrics, "top5", 0.0) or 0.0),
        "cls_int8_exported": bool(cls_int8_ok),
        "det_map50": float(getattr(det_metrics.box, "map50", 0.0) or 0.0),
        "det_map50_95": float(getattr(det_metrics.box, "map", 0.0) or 0.0),
        "det_int8_exported": bool(det_int8_ok),
    }
    (bundle_stage / "eval_metrics.json").write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")

    args.out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out_tar, "w:gz") as tf:
        tf.add(bundle_stage, arcname="ak_ui_v1")

    print("[train] metrics:", json.dumps(metrics_report, ensure_ascii=False, indent=2), flush=True)
    print(f"[train] archived bundle -> {args.out_tar}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
