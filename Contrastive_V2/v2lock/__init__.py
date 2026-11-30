"""Khoá V2 (đề cương §9, khoá 30/11/2026): cấu hình, mã băm code và manifest mà mọi run V2 phải khớp.

Thư mục này nằm ngoài danh sách file bị hash của V2 (`v2_common.source_files_v2` chỉ hash `Contrastive_V2/*.py` ở cấp gốc),
nên sửa khoá không làm đổi hash code. Đỏ ở test `test_v2_lock_matches_code` nghĩa là code V2 đã đổi: không train tiếp.
- `manifests`: `splits_v2` (trùng khoá V1).
- `manifests_v2`: `splits_v2_v2`, tái tạo ở local từ list + `ActionUnit_Labels` gốc (30/11), kiểm chéo 8 AU từng frame fit.
"""
import json
from pathlib import Path

from stage2_decoder.contrast_ci import LOCK as LOCK_V1, source_digest

VARIANTS_V2 = {
    "base2": dict(pseudo="v2", expr_w=.05, sacon=False, iat=False),
    "sacon": dict(pseudo="v2", expr_w=.05, sacon=True, iat=False),
    "base2_argmax": dict(pseudo="v1", expr_w=.05, sacon=False, iat=False),
    "base2_noexpr": dict(pseudo="none", expr_w=0., sacon=False, iat=False),
    "iat": dict(pseudo="v2", expr_w=.05, sacon=False, iat=True),
}
SETTINGS_V2 = dict(subjects_per_batch=4, frames_per_subject=8, temperature=.1, hard_weight=1., momentum=.999,
                   on_queue=1024, off_queue=4096, warmup=3, c5_batches=200, c5_ratio=.5, c5_layer="backbone.layer4",
                   iat_lambda=.5, iat_feature="V_a.mean(1)", proj_dim=128, threshold=.5, precision="float32",
                   val_per_epoch=1, ema_decay=0., backbone_lr_mult=1.)
SEEDS, FOLDS = (0, 1, 2), (1, 2, 3)

LOCK_V2 = dict(
    common=dict(arc="resnet50", epochs=20, batch_size=32, workers=4, lr=1e-4, weight_decay=5e-4, pretrained=True),
    variants=VARIANTS_V2,
    settings=SETTINGS_V2,
    env=LOCK_V1["env"],
    manifests=LOCK_V1["manifests"],
    manifests_v2={1: "7560cb251e41f1db9958449d447f111d9e9261d28327ee4721230755350b624b",
                  2: "32f694224150539907d3d03c0d34510cc3369954315036c16b26ba969015d039",
                  3: "530bd17bb1c824c3a74dfc965fc83bac818df3e6b319c5a54b6ef4f3a6b7976d"},
    source="e135f677a49fac70f8a2ba051ee89a28c9102d67ef37105f34bdb212237c470e",
    # dòng (b): manifest gộp fit + val (refit.run.derive, như refit V1) và manifest V2 của nó, tái tạo ở local 1/12
    refit_manifests={1: "c9bf77b575788c1c48342cabcb935772be8487d8c0b16c611ff55a754870f08e",
                     2: "d0a85ab95ca626a0440252b824dcb8f67a3dbc64d7f7b63d53a1931d44327537",
                     3: "07fec4fe624e2ad07e14e3b0d191d6e645f9f8423ac4c9b869f88a73f4d3a633"},
    refit_manifests_v2={1: "0dcd523fa1834e67aabfede5fdb6d2f6ba6f909d32d555f4c77b704e8ee64a4c",
                        2: "a73dea4c716788d0e4ebbabdd99e59ddb78327659b7b957dd246cbc0a1a755f0",
                        3: "132bdea9a4eb3d9a64f4ed6a8cf03e28e51bb1b589ec95662d8f24de44efa657"},
)


def jobs_v2():
    """Thứ tự train: seed → fold → variant, nên mọi variant của một cặp fold/seed đi liền nhau."""
    return [(v, k, s) for s in SEEDS for k in FOLDS for v in VARIANTS_V2]


def expected_config_v2(v, k, s, lock=LOCK_V2):
    c = lock["common"]
    return dict(protocol="V2", variant=v, seed=s, fold=k, arc=c["arc"], epochs=c["epochs"], batch_size=c["batch_size"],
                workers=c["workers"], lr=c["lr"], weight_decay=c["weight_decay"], pretrained=c["pretrained"],
                gamma=lock["variants"][v]["expr_w"], variant_settings=lock["variants"][v], common=lock["settings"],
                environment_versions=lock["env"], manifest_hash=lock["manifests"][k],
                manifest_v2_hash=lock["manifests_v2"][k])


def config_problems_v2(cfg, v, k, s, lock=LOCK_V2):
    """So config.json của một run V2 với khoá. `alpha` (quy tắc C5) đo riêng từng run: chỉ kiểm có/không."""
    out = []
    want = expected_config_v2(v, k, s, lock)
    got = {key: val for key, val in cfg.items() if key not in ("source_hashes", "alpha")}
    bad = sorted(key for key in set(want) | set(got) if key not in want or key not in got or want[key] != got[key])
    if bad:
        out.append(f"config lệch khoá ở {bad}")
    if source_digest(cfg.get("source_hashes", {})) != lock["source"]:
        out.append("hash code lệch khoá")
    alpha = cfg.get("alpha")
    if lock["variants"][v]["sacon"] != (isinstance(alpha, (int, float)) and alpha > 0):
        out.append(f"alpha {alpha!r} không hợp với variant {v}")
    return out


def run_problems_v2(run, v, k, s, lock=LOCK_V2):
    try:
        cfg = json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))
        hist = json.loads((Path(run) / "history.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["thiếu hoặc hỏng config.json / history.json"]
    out = config_problems_v2(cfg, v, k, s, lock)
    n = lock["common"]["epochs"]
    if [r.get("epoch") for r in hist] != list(range(1, n + 1)):
        out.append(f"history chưa đủ {n} epoch")
    if not (Path(run) / "best.pt").exists():
        out.append("thiếu best.pt")
    return out
