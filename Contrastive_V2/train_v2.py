"""Train V2 (đề cương §9, khoá 30/11/2026). Chạy với bất kỳ cwd nào; script tự chuyển về Contrastive_V1.

  python Contrastive_V2/train_v2.py train --variant sacon --seed 0 --data-root <DATA> \
      --manifest <Sym>/splits_v2/fold2.json --manifest-v2 <Sym>/splits_v2_v2/fold2.json --output <run> --workers 4

Evaluate dùng đúng lệnh của V1 (checkpoint V2 cùng cấu trúc detector, config có cùng các khoá V1 cần):
  python train_contrastive.py evaluate --split val --checkpoint <run>/best.pt --data-root <DATA> --manifest <splits_v2>/foldK.json ...
nên Tầng 2 (`stage2_decoder.run_all`) chạy thẳng trên thư mục run V2.

Mọi variant V2 cùng fold/seed có cùng hash khởi tạo detector (và trùng V1 trên cùng máy): module chỉ có ở một vài
variant (momentum encoder, queue, head subject) được tạo sau khi tính hash, không rút số từ RNG train.
"""
import argparse
import importlib.metadata
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import v2_common as C  # noqa: F401  (đặt sys.path cho V1 trước các import dưới)

import numpy as np
import torch
import torch.nn.functional as F

from experiment_data import MATRIX_PATH, ExperimentFrames, digest
from model.SymStage1 import EMB_DIM, MEFARGStage1
from train_contrastive import atomic_save, predict, seed_all, state_digest
from utils import WeightedAsymmetricLoss
from v2_data import FitFramesV2, load_manifest_v2, loader_v2
from v2_losses import GlobalSALoss, MomentumKeyEncoder, NodeSALoss, PerAUQueues, SubjectHead, c5_alpha
from v2_pseudo import masked_expr_bce, v1_targets, v2_targets

REPO = C.V2_ROOT.parent
VARIANTS = {
    "base2": dict(pseudo="v2", expr_w=.05, sacon=False, iat=False),
    "sacon": dict(pseudo="v2", expr_w=.05, sacon=True, iat=False),
    "base2_argmax": dict(pseudo="v1", expr_w=.05, sacon=False, iat=False),
    "base2_noexpr": dict(pseudo="none", expr_w=0., sacon=False, iat=False),
    "iat": dict(pseudo="v2", expr_w=.05, sacon=False, iat=True),
}
COMMON = dict(subjects_per_batch=4, frames_per_subject=8, temperature=.1, hard_weight=1., momentum=.999,
              on_queue=1024, off_queue=4096, warmup=3, c5_batches=200, c5_ratio=.5, c5_layer="backbone.layer4",
              iat_lambda=.5, iat_feature="V_a.mean(1)", proj_dim=128, threshold=.5, precision="float32",
              val_per_epoch=1, ema_decay=0., backbone_lr_mult=1.)


def build_config(args, m, variant):
    return dict(protocol="V2", variant=args.variant, seed=args.seed, fold=m["fold"], arc=args.arc,
                epochs=args.epochs, batch_size=args.batch_size, workers=args.workers, lr=args.lr,
                weight_decay=args.weight_decay, pretrained=not args.no_pretrained, gamma=variant["expr_w"],
                variant_settings=variant, common=COMMON,
                environment_versions={k: importlib.metadata.version(k) for k in ("torch", "torchvision", "numpy", "timm", "pillow")},
                manifest_hash=digest(args.manifest), manifest_v2_hash=digest(args.manifest_v2),
                source_hashes=C.source_files_v2())


def train(args):
    variant = VARIANTS[args.variant]
    if args.batch_size != COMMON["subjects_per_batch"] * COMMON["frames_per_subject"]:
        raise ValueError("batch-size phải bằng 4 × 8 = 32 (sampler P×K đã đăng ký)")
    if args.epochs <= 0 or args.lr <= 0 or args.weight_decay < 0 or args.workers < 0:
        raise ValueError("epochs/lr > 0, weight-decay/workers >= 0")
    if args.stop_after is not None and args.stop_after <= 0:
        raise ValueError("stop-after must be positive")
    m, extra = load_manifest_v2(args.manifest_v2, args.manifest, args.data_root)
    device = torch.device(args.device)
    config = build_config(args, m, variant)
    seed_all(args.seed)
    model = MEFARGStage1(num_aus=8, num_expr=7, backbone=args.arc, use_contrastive=True, proj_dim=128,
                         pretrained=not args.no_pretrained and not args.resume)
    init_hash = state_digest(model)
    model.to(device)
    fit = FitFramesV2(args.data_root, m, extra)
    val = ExperimentFrames(args.data_root, m, "val")
    with torch.random.fork_rng(devices=[]):                # module riêng của variant: không đụng RNG train
        torch.manual_seed(args.seed + 424242)
        subject_head = SubjectHead(EMB_DIM, len(fit.subjects), COMMON["iat_lambda"]).to(device) if variant["iat"] else None
    key_encoder = MomentumKeyEncoder(model, COMMON["momentum"]) if variant["sacon"] else None
    queues = PerAUQueues(8, COMMON["proj_dim"], COMMON["on_queue"], COMMON["off_queue"]).to(device) if variant["sacon"] else None
    params = list(model.parameters()) + (list(subject_head.parameters()) if subject_head is not None else [])
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(.9, .999))
    wal = WeightedAsymmetricLoss(weight=torch.tensor(m["train_weights"], device=device))
    matrix = torch.tensor(np.load(MATRIX_PATH), device=device, dtype=torch.float32)
    gsa = GlobalSALoss(COMMON["temperature"], COMMON["hard_weight"])
    nsa = NodeSALoss(COMMON["temperature"], COMMON["hard_weight"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    start, best, history, alpha = 0, -1., [], None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if {k: v for k, v in ckpt["config"].items() if k != "alpha"} != config:
            raise ValueError("Resume config/source/split differs; use the original run configuration")
        if Path(args.resume).resolve().parent != output.resolve():
            raise ValueError("Resume into the original output directory (preserve best.pt)")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if key_encoder is not None:
            key_encoder.module.load_state_dict(ckpt["key_state_dict"], strict=True)
            queues.load_state_dict(ckpt["queues"])
        if subject_head is not None:
            subject_head.load_state_dict(ckpt["subject_head"])
        start, best, history = ckpt["epoch"] + 1, ckpt["best_val_f1"], ckpt["history"]
        init_hash, alpha, config = ckpt["initial_detector_hash"], ckpt["config"].get("alpha"), ckpt["config"]
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
        if device.type == "cuda" and ckpt["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    else:
        if (output / "config.json").exists() or (output / "last.pt").exists():
            raise FileExistsError("Run already exists; use --resume or a new output directory")
        if variant["sacon"]:
            probe = loader_v2(fit, args.workers, args.seed * 10000 + 777777)     # bộ sinh riêng cho C5
            alpha, used = c5_alpha(model, key_encoder, probe, wal, gsa, nsa, device,
                                   COMMON["c5_batches"], COMMON["c5_ratio"])
            print(f"C5: alpha = {alpha:.6g} từ {used} batch fit", flush=True)
        config = dict(config, alpha=alpha)
        for name in config["source_hashes"]:
            dest = output / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, dest)
        shutil.copy2(args.manifest, output / "manifest.json")
        shutil.copy2(args.manifest_v2, output / "manifest_v2.json")
        environment = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                           device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           packages={p.metadata["Name"]: p.version for p in importlib.metadata.distributions() if p.metadata["Name"]})
        (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
        (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(json.dumps(dict(config=config, initial_detector_hash=init_hash), indent=2))
    if args.stop_after is not None and start >= args.stop_after:
        print("Requested pilot stop epoch already reached; no additional training.")
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def make_checkpoint(epoch, full):
        ck = dict(state_dict=model.state_dict(), epoch=epoch, progress=epoch + 1, config=config,
                  initial_detector_hash=init_hash, manifest=m, history=history, best_val_f1=best)
        if full:
            ck.update(optimizer=optimizer.state_dict(), rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                      rng_torch=torch.get_rng_state(),
                      rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                      key_state_dict=key_encoder.module.state_dict() if key_encoder is not None else None,
                      queues=queues.state_dict() if queues is not None else None,
                      subject_head=subject_head.state_dict() if subject_head is not None else None)
        return ck

    for epoch in range(start, args.epochs):
        tick = time.perf_counter()
        seed_all(args.seed * 10000 + epoch + 1000)
        data = loader_v2(fit, args.workers, args.seed * 10000 + epoch)
        model.train()
        sums = dict(total=0., wa=0., we=0., global_sa=0., node_sa=0., identity=0., expr_kept=0.)
        eligible, seen = np.zeros(8), 0
        for step, (images, labels, extra4, subj) in enumerate(data):
            lr = args.lr * (1 + np.cos(np.pi * (epoch + step / len(data)) / args.epochs)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            images, labels, extra4, subj = images.to(device), labels.to(device), extra4.to(device), subj.to(device)
            optimizer.zero_grad(set_to_none=True)
            values = model(images, return_proj=variant["sacon"])
            va, _, pa, pe = values[:4]
            zero = pa.sum() * 0.
            lwa = wal(pa, labels)
            if variant["pseudo"] == "v2":
                targets, keep = v2_targets(labels, extra4)
            elif variant["pseudo"] == "v1":
                targets, keep = v1_targets(labels, matrix)
            else:
                targets, keep = None, torch.zeros(len(labels), device=device)
            lwe = masked_expr_bce(pe, targets, keep) if variant["expr_w"] else zero
            lg = ln = lid = zero
            keys = None
            if variant["sacon"]:
                keys = key_encoder.keys(images)
                lg = gsa(values[4], labels, subj)
                ln = nsa(values[5], keys, labels, subj, queues)
                eligible += nsa.last_eligible.cpu().numpy()
            if variant["iat"]:
                lid = F.cross_entropy(subject_head(va.mean(1)), subj)
            ramp = min(1., (epoch + step / len(data)) / COMMON["warmup"])
            loss = lwa + variant["expr_w"] * lwe + ramp * (alpha or 0.) * (lg + ln) + lid
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch={epoch}, step={step}")
            loss.backward()
            optimizer.step()
            if variant["sacon"]:
                key_encoder.update(model)
                queues.enqueue(keys, labels, subj)
            bs = len(labels)
            seen += bs
            for name, value in zip(sums, [loss, lwa, lwe, lg, ln, lid, keep.mean()]):
                sums[name] += float(value.detach()) * bs
            if step % 100 == 0:
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{len(data)} loss={loss.item():.5f}", flush=True)
        validation, _, _ = predict(model, val, args.batch_size, args.workers, device)
        improved = validation["macro_f1"] > best
        best = max(best, validation["macro_f1"])
        if improved:
            atomic_save(make_checkpoint(epoch, full=False), output / "best.pt")
        record = dict(epoch=epoch + 1, train={k: v / seen for k, v in sums.items()}, val=validation,
                      seconds=time.perf_counter() - tick, alpha=alpha,
                      node_eligible_batch_fraction=(eligible / len(data)).tolist(),
                      peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        history.append(record)
        atomic_save(make_checkpoint(epoch, full=True), output / "last.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
        if args.stop_after is not None and epoch + 1 >= args.stop_after:
            break


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--variant", choices=VARIANTS, required=True)
    tr.add_argument("--data-root", required=True)
    tr.add_argument("--manifest", required=True, help="manifest gốc splits_v2/foldK.json")
    tr.add_argument("--manifest-v2", required=True, help="manifest V2 splits_v2_v2/foldK.json")
    tr.add_argument("--output", required=True)
    tr.add_argument("--arc", default="resnet50", choices=["resnet50"])
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--weight-decay", type=float, default=5e-4)
    tr.add_argument("--no-pretrained", action="store_true", help="chỉ cho smoke/test")
    tr.add_argument("--resume", default="")
    tr.add_argument("--stop-after", type=int)
    tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    for name in ("data_root", "manifest", "manifest_v2", "output", "resume"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).resolve()))
    os.chdir(C.V1_ROOT)                     # V1 nạp trọng số ImageNet bằng đường dẫn tương đối 'checkpoints/'
    train(args)


if __name__ == "__main__":
    main()
