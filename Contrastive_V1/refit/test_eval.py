"""Evaluate outer test cho model refit (dòng b): `last.pt` của một run refit V1 (runs_refit1) hoặc V2 (runs_refit_v2).

Lệnh evaluate của train_contrastive chỉ nhận best.pt của run đủ 20 epoch, nên refit (dừng ở epoch E, model last.pt)
có đường riêng ở đây. Chỉ gọi trong lần mở test duy nhất (stage2_decoder.open_test). Ghi
<run>/evaluation/test_metrics.json + test_predictions.npz cùng định dạng train_contrastive.evaluate, thêm `refit: true`.
Thư mục refit/ không thuộc danh sách file bị hash.
"""
import json
from pathlib import Path

import numpy as np
import torch

from experiment_data import AU_NAMES, ExperimentFrames, digest, load_manifest
from model.SymStage1 import MEFARGStage1
from refit.run import refit_loader
from train_contrastive import predict, restore_detector


def evaluate_refit(run, data_root, manifest, batch_size=32, workers=4, device=None):
    """`manifest` = manifest refit (fit ∪ val) đúng bản đã train; tập test là test của fold, không đổi."""
    run = Path(run)
    out = run / "evaluation"
    target = out / "test_metrics.json"
    if target.exists() and (out / "test_predictions.npz").exists():
        return json.loads(target.read_text(encoding="utf-8"))
    rec = json.loads((run / "refit.json").read_text(encoding="utf-8"))
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg != json.loads((run / "config.json").read_text(encoding="utf-8")):
        raise ValueError(f"{run}: last.pt và config.json khác nhau")
    if rec["model"] != "last.pt" or ckpt["epoch"] + 1 != rec["E"]:
        raise ValueError(f"{run}: last.pt không phải model refit dừng ở epoch E={rec['E']}")
    if digest(manifest) != cfg["manifest_hash"]:
        raise ValueError(f"{run}: manifest {manifest} không phải bản đã dùng để refit")
    m = refit_loader(load_manifest)(manifest, data_root)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = MEFARGStage1(num_aus=8, num_expr=7, backbone=cfg["arc"], use_contrastive=False, pretrained=False)
    restore_detector(model, ckpt)
    model.to(device)
    data = ExperimentFrames(data_root, m, "test")
    result, labels, probs = predict(model, data, batch_size, workers, device)
    result.update(variant=cfg["variant"], seed=cfg["seed"], fold=m["fold"], split="test", stage=1, refit=True,
                  config=cfg, initial_detector_hash=ckpt["initial_detector_hash"], checkpoint_hash=digest(run / "last.pt"),
                  selected_epoch=rec["E"], selected_progress=rec["E"], au_names=AU_NAMES)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "test_predictions.npz", labels=labels, probabilities=probs, paths=np.asarray(data.paths),
                        subjects=np.asarray([p.split("/")[0] for p in data.paths]))
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
