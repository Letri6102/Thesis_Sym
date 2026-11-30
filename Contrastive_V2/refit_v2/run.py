"""Refit V2 — dòng (b) của V2 (đề cương §9.5): `base2` và `sacon` train lại trên ĐỦ 18 subject outer-train (fit + inner val),
cùng code và khoá V2, dừng sau epoch E mà run (a) tương ứng chọn trên inner val; model là last.pt. Quy trình giống hệt
refit V1 (Contrastive_V1/refit): manifest gộp suy ra bằng `refit.run.derive` (trọng số L_wa tính lại trên 18 subject,
64 frame "mồi" của val cũ chỉ để vòng train chạy được). Riêng V2 cần thêm nhãn AU5/15/17/20 cho cả frame val cũ.

  write_manifests_v2(...)  → <DATA>/refit_v2/manifests/fold{k}.json (+ .orig.json) và manifests_v2/fold{k}.json
  jobs(...)                → run refit còn phải làm, E lấy từ history của run (a)
  one_cmd(...)             → python Contrastive_V2/refit_v2/run.py one <tham số của train_v2.py train>
  finish(...)              → kiểm run vừa xong (đủ E epoch, config đúng khoá refit) và ghi refit.json
Thư mục refit_v2/ không thuộc danh sách file bị hash của V2.
"""
import hashlib
import json
import sys
from pathlib import Path

V2_DIR = Path(__file__).resolve().parents[1]
V1_DIR = V2_DIR.parent / "Contrastive_V1"
for p in (V1_DIR, V2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v2_common as C  # noqa: E402
import v2_data as D  # noqa: E402
from experiment_data import AU_NAMES, digest, load_manifest, read_partition  # noqa: E402
from refit import run as R1  # noqa: E402
from v2lock import LOCK_V2, SEEDS, FOLDS, config_problems_v2, run_problems_v2  # noqa: E402

VARIANTS = ("base2", "sacon")                  # chỉ cặp chính có dòng (b) (đề cương §9.5)
STUB_FILE = R1.STUB_FILE


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refit_lock(lock, k):
    return dict(lock, manifests={**lock["manifests"], k: lock["refit_manifests"][k]},
                manifests_v2={**lock["manifests_v2"], k: lock["refit_manifests_v2"][k]})


def make_refit_manifest_v2(refit_base, data, labels_root):
    """Như v2_data.make_manifest_v2 nhưng cho manifest refit (fit = fit ∪ val): nhãn 4 AU thêm cho mọi frame train."""
    m = R1.refit_loader(load_manifest)(refit_base, data)
    paths, labels, _ = read_partition(data, m["fold"], "train")
    cache, extra = {}, []
    for i in m["fit_indices"]:
        subject, t = D.frame_index(paths[i])
        if subject not in cache:
            cache[subject] = {au: D.read_au(labels_root, subject, au) for au in C.ALL_AUS}
        lab = cache[subject]
        if [int(lab[au][t]) for au in AU_NAMES] != labels[i].astype(int).tolist():
            raise ValueError(f"{paths[i]}: nhãn 8 AU trong ActionUnit_Labels khác list đang dùng")
        extra.append(sum(int(lab[au][t]) << b for b, au in enumerate(C.EXTRA_AUS)))
    return dict(schema=D.SCHEMA, fold=m["fold"], base_manifest=Path(refit_base).name, base_manifest_hash=digest(refit_base),
                extra_aus=C.EXTRA_AUS, n_fit=len(extra), extra_fit="".join(f"{v:x}" for v in extra))


def write_manifests_v2(splits, data, labels_root, root, lock=LOCK_V2):
    """Ghi manifest refit (V1 derive) và manifest V2 refit vào <root>; kiểm trùng khoá từng byte, không ghi đè bản khác."""
    root = Path(root)
    base = R1.write_manifests(splits, data, root)
    out = root / "manifests_v2"
    out.mkdir(parents=True, exist_ok=True)
    for k in FOLDS:
        if base[k] != lock["refit_manifests"][k]:
            raise SystemExit(f"Manifest refit fold{k} khác khoá V2")
        text = json.dumps(make_refit_manifest_v2(root / "manifests" / f"fold{k}.json", data, labels_root), indent=2).encode("utf-8")
        if hashlib.sha256(text).hexdigest() != lock["refit_manifests_v2"][k]:
            raise SystemExit(f"Manifest V2 refit fold{k} khác khoá: ActionUnit_Labels khác bản đã dùng để khoá")
        f = out / f"fold{k}.json"
        if f.exists() and f.read_bytes() != text:
            raise SystemExit(f"{f} đã có và khác: không ghi đè")
        f.write_bytes(text)
    return root


def a_problems(run_a, v, k, s, lock=LOCK_V2):
    bad = run_problems_v2(run_a, v, k, s, lock)
    return [b for b in bad if b != "thiếu best.pt"] if (Path(run_a) / STUB_FILE).exists() else bad


def jobs(runs_a, root, data, seeds=SEEDS, folds=FOLDS, lock=LOCK_V2):
    """Run refit còn phải làm (run (a) chưa xong hoặc lệch khoá thì bỏ qua, ghi lý do). Manifest refit ở <data>/refit_v2."""
    data, todo, skipped = Path(data), [], []
    for k in FOLDS:
        for name, key in (("manifests", "refit_manifests"), ("manifests_v2", "refit_manifests_v2")):
            f = data / "refit_v2" / name / f"fold{k}.json"
            if not f.exists() or sha256(f) != lock[key][k]:
                raise SystemExit(f"{f} thiếu hoặc khác khoá V2: chạy lệnh manifest của runner V2")
    for s in SEEDS:
        for k in FOLDS:
            for v in VARIANTS:
                if s not in seeds or k not in folds:
                    continue
                run_a = Path(runs_a) / v / f"fold{k}" / f"seed{s}"
                bad = a_problems(run_a, v, k, s, lock)
                if bad:
                    skipped.append(f"{v}/fold{k}/seed{s}: run (a) chưa dùng được ({bad[0]})")
                    continue
                out = Path(root) / v / f"fold{k}" / f"seed{s}"
                if (out / "refit.json").exists():
                    continue
                todo.append(dict(variant=v, fold=k, seed=s, E=R1.selected_epoch(run_a), run_a=str(run_a), out=str(out),
                                 manifest=str(data / "refit_v2" / "manifests" / f"fold{k}.json"),
                                 manifest_v2=str(data / "refit_v2" / "manifests_v2" / f"fold{k}.json")))
    return todo, skipped


def one_cmd(job, data, python=sys.executable, lock=LOCK_V2):
    c = lock["common"]
    cmd = [python, "-u", str(Path(__file__).resolve()), "one", "--variant", job["variant"], "--seed", str(job["seed"]),
           "--arc", c["arc"], "--data-root", str(data), "--manifest", job["manifest"], "--manifest-v2", job["manifest_v2"],
           "--output", job["out"], "--epochs", str(c["epochs"]), "--batch-size", str(c["batch_size"]),
           "--workers", str(c["workers"]), "--stop-after", str(job["E"])]
    if (Path(job["out"]) / "last.pt").exists():
        cmd += ["--resume", str(Path(job["out"]) / "last.pt")]
    return cmd


def finish(job, lock=LOCK_V2):
    out = Path(job["out"])
    if R1.n_epochs(out) != job["E"] or not (out / "last.pt").exists():
        raise SystemExit(f"{out}: refit chưa đủ {job['E']} epoch")
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    bad = config_problems_v2(cfg, job["variant"], job["fold"], job["seed"], refit_lock(lock, job["fold"]))
    if bad:
        raise SystemExit(f"{out}: config refit lệch khoá V2 {bad}")
    rec = dict(job, model="last.pt", source_history_sha256=sha256(Path(job["run_a"]) / "history.json"),
               wrapper_sha256=sha256(Path(__file__)))
    (out / "refit.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["one"]:
        raise SystemExit(__doc__)
    import experiment_data
    import train_v2
    D.load_manifest = R1.refit_loader(experiment_data.load_manifest)     # manifest refit: kiểm bằng derive(bản gốc)
    train_v2.main(["train", *argv[1:]])


if __name__ == "__main__":
    main()
