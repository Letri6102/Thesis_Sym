"""Runner V2 (đề cương §9, khoá 30/11/2026) cho máy 5090 và Colab. Dùng lại phần chung của runner V1 (launch, bận,
bàn giao, quy tắc cặp, ghi máy train); riêng phần khoá, manifest V2, lệnh train và tiến độ là của V2.

  <py> pc/train_v2_run.py manifest --data <DATA> --labels <ActionUnit_Labels>   # sinh <DATA>/splits_v2_v2, kiểm khoá
  <py> pc/train_v2_run.py check    --data <DATA>
  <py> pc/train_v2_run.py smoke    --data <DATA>                    # 1 epoch base2 + sacon, fold 2 seed 0
  <py> pc/train_v2_run.py train    --data <DATA> --seeds 0 1 2      # chạy lại là tiếp tục
  <py> pc/train_v2_run.py refit    --data <DATA> --seeds 0 1 2      # dòng (b) của base2 và sacon
  <py> pc/train_v2_run.py progress [--watch 60] | status
  <py> pc/train_v2_run.py send | receive                            # bàn giao giữa Colab và máy 5090, như V1

Run nằm ở <out>/runs_v2/<variant>/fold<k>/seed<s>/, refit ở <out>/runs_refit_v2/ (out mặc định pc_runs; Colab: MyDrive/Sym).
Zip: v2_*, v2refit_*, partial_v2_*, partial_v2refit_*, v2stubs_*; runner V1 bỏ qua các zip này và ngược lại, nên hai bộ dùng chung được một thư mục nhận.
Chỉ train V2 sau khi đủ 18 run V1 (CLAUDE.md §6). Không evaluate, không đụng test.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "Contrastive_V2"
sys.path.insert(0, str(ROOT / "pc"))
import train_18_run as PC  # noqa: E402  (đặt sys.path cho Contrastive_V1)

sys.path.insert(0, str(V2_DIR))
from stage2_decoder.contrast_ci import source_digest  # noqa: E402
from v2lock import LOCK_V2, VARIANTS_V2, config_problems_v2, jobs_v2, run_problems_v2  # noqa: E402

KIND, RUNS = "v2", "runs_v2"
KIND_REFIT, RUNS_REFIT = "v2refit", "runs_refit_v2"
ZIP_RE_V2 = re.compile(r"(partial_)?(v2refit|v2)_(" + "|".join(sorted(VARIANTS_V2, key=len, reverse=True))
                       + r")_fold([123])_seed([012])")
say = PC.say


def log_name(v, k, s, kind=KIND):
    return f"{kind}_{v}_fold{k}_seed{s}"


def _refit():
    from refit_v2 import run as RV
    return RV


def siblings(v):
    return [x for x in VARIANTS_V2 if x != v]


def make_check(out, lock):
    def check(item, kind, v, k, s, cfg):
        if kind == KIND_REFIT:
            RV = _refit()
            if v not in RV.VARIANTS:
                return "rejected", f"{v} không có dòng (b)"
            bad = config_problems_v2(cfg, v, k, s, RV.refit_lock(lock, k))
        else:
            bad = config_problems_v2(cfg, v, k, s, lock)
        if bad:
            return "rejected", f"lệch khoá: {bad}"
        stub = (item / PC.STUB_FILE).exists()
        if not stub and not (item / "last.pt").exists():
            return "rejected", "thiếu last.pt"
        if kind == KIND and PC.is_done(item, lock["common"]["epochs"]) and not stub:
            bad = run_problems_v2(item, v, k, s, lock)
            if bad:
                return "rejected", f"chưa đủ: {bad}"
        if kind == KIND_REFIT and (item / "refit.json").exists():
            run_a = run_dir(out, v, k, s)
            if RV.a_problems(run_a, v, k, s, lock):
                return "wait", "chưa có run (a) tương ứng ở đây"
            if json.loads((item / "refit.json").read_text(encoding="utf-8"))["E"] != RV.R1.selected_epoch(run_a):
                return "rejected", "E khác epoch run (a) chọn"
        return None
    return check


def _done(kind, rd, epochs):
    if kind == KIND:
        return PC.is_done(rd, epochs)
    return (Path(rd) / "refit.json").exists() and ((Path(rd) / PC.STUB_FILE).exists() or (Path(rd) / "last.pt").exists())


PROTO_V2 = dict(kinds={KIND: RUNS, KIND_REFIT: RUNS_REFIT}, jobs=jobs_v2, zip_re=ZIP_RE_V2, stub_prefix="v2stubs_",
                siblings=siblings, done=_done, log_name=lambda kind, v, k, s: log_name(v, k, s, kind),
                make_check=make_check)


def run_dir(out, v, k, s):
    return Path(out) / RUNS / v / f"fold{k}" / f"seed{s}"


# ---------------------------------------------------------------- manifest V2
def manifest(data, labels, lock=LOCK_V2):
    """Sinh <DATA>/splits_v2_v2 từ <DATA>/splits_v2 + ActionUnit_Labels gốc; lệch khoá một byte là dừng."""
    import v2_data as D
    data, labels = Path(data), Path(labels)
    out = data / "splits_v2_v2"
    out.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 3):
        base = data / "splits_v2" / f"fold{k}.json"
        if not base.exists() or PC.sha256(base) != lock["manifests"][k]:
            raise SystemExit(f"{base} thiếu hoặc khác khoá: chép splits_v2 đúng bản trước")
        text = json.dumps(D.make_manifest_v2(base, data, labels), indent=2).encode("utf-8")
        target = out / f"fold{k}.json"
        tmp = target.with_suffix(".json.partial")
        tmp.write_bytes(text)
        if PC.sha256(tmp) != lock["manifests_v2"][k]:
            tmp.unlink()
            raise SystemExit(f"Manifest V2 fold{k} khác khoá: ActionUnit_Labels ở {labels} khác bản đã dùng để khoá")
        os.replace(tmp, target)
        say(f"  splits_v2_v2/fold{k}.json: trùng khoá")
    _refit().write_manifests_v2(data / "splits_v2", data, labels, data / "refit_v2", lock)
    say("  refit_v2/manifests + manifests_v2 (dòng b): trùng khoá")
    return out


# ---------------------------------------------------------------- check
PROBE_V2 = r"""
import sys, json, importlib.metadata as M
sys.path.insert(0, sys.argv[1])
from v2_common import source_files_v2
import torch
gpu = None
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    x = torch.randn(4, 3, 64, 64, device="cuda")
    y = torch.nn.Conv2d(3, 8, 3).cuda()(x).relu().mean()
    y.backward()
    torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    gpu = dict(name=p.name, gb=round(p.total_memory / 1e9, 1))
env = {k: M.version(k) for k in ("torch", "torchvision", "numpy", "timm", "pillow")}
print("PROBE" + json.dumps(dict(src=source_files_v2(), env=env, gpu=gpu)))
"""


def check(data, out=PC.OUT, lock=LOCK_V2, weight=PC.WEIGHT, weight_prefix=PC.WEIGHT_PREFIX, need_gpu=True):
    data = Path(data)
    for sub, key in (("splits_v2", "manifests"), ("splits_v2_v2", "manifests_v2")):
        for k in (1, 2, 3):
            f = data / sub / f"fold{k}.json"
            if not f.exists() or PC.sha256(f) != lock[key][k]:
                raise SystemExit(f"{f} thiếu hoặc khác khoá V2: chạy lệnh manifest")
    if not (data / ".img_ok").exists():
        raise SystemExit(f"Chưa có ảnh trong {data}")
    if not weight.exists() or not PC.sha256(weight).startswith(weight_prefix):
        raise SystemExit(f"Thiếu hoặc sai {weight}")
    r = subprocess.run([sys.executable, "-c", PROBE_V2, str(V2_DIR)], cwd=PC.CODE, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONUTF8="1"))
    if r.returncode:
        raise SystemExit("Kiểm code/GPU lỗi:\n" + r.stderr[-3000:])
    got = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("PROBE"))[5:])
    if source_digest(got["src"]) != lock["source"]:
        raise SystemExit("Code V2 (hoặc V1) KHÁC bản đã khoá: kéo đúng commit trên main, không sửa Contrastive_V1/ hay Contrastive_V2/")
    if got["env"] != lock["env"]:
        raise SystemExit(f"Thư viện khác khoá: {got['env']}\nChạy lại: python pc/setup_env.py")
    if need_gpu and not got["gpu"]:
        raise SystemExit("torch không thấy GPU")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if free < PC.MIN_FREE_GB:
        raise SystemExit(f"Ổ chứa {out} còn {free:.0f} GB, cần {PC.MIN_FREE_GB} GB")
    say(f"Khoá V2 OK | GPU {got['gpu']} | ổ trống {free:.0f} GB")
    return got


# ---------------------------------------------------------------- train
def train_cmd(data, v, k, s, out_dir, lock=LOCK_V2, extra=()):
    c, data = lock["common"], Path(data)
    return [sys.executable, "-u", str(V2_DIR / "train_v2.py"), "train", "--variant", v, "--seed", str(s),
            "--arc", c["arc"], "--data-root", str(data), "--manifest", str(data / "splits_v2" / f"fold{k}.json"),
            "--manifest-v2", str(data / "splits_v2_v2" / f"fold{k}.json"), "--output", str(out_dir),
            "--epochs", str(c["epochs"]), "--batch-size", str(c["batch_size"]), "--workers", str(c["workers"]), *extra]


def sibling_problem(out, v, k, s, here):
    """Mọi variant cùng fold/seed phải cùng hash khởi tạo: run mới chỉ tạo khi máy này cho đúng hash của run đã có."""
    for sib in siblings(v):
        rd = run_dir(out, sib, k, s)
        pi = PC.run_init(rd) if (rd / "config.json").exists() else None
        if pi:
            mine = here(s)
            return None if pi == mine else f"{sib} cùng fold/seed khởi tạo {pi[:12]}…, máy này cho {mine[:12]}…"
    return None


def pair_problem(out, k, s, epochs):
    inits = {v: PC.run_init(run_dir(out, v, k, s)) for v in VARIANTS_V2 if PC.is_done(run_dir(out, v, k, s), epochs)}
    if len(set(inits.values())) > 1 or None in inits.values():
        return f"fold{k}/seed{s}: " + ", ".join(f"{v} {str(h)[:12]}…" for v, h in inits.items())
    return None


def v1_missing(out, epochs=20):
    """Run V1 chưa xong ở <out>/runs_aug1 (bản tóm tắt DONE_ELSEWHERE của máy kia tính là xong)."""
    return [f"{v}/fold{k}/seed{s}" for v, k, s in PC.jobs()
            if not PC.is_done(Path(out) / "runs_aug1" / v / f"fold{k}" / f"seed{s}", epochs)]


def train(data, seeds, folds=(1, 2, 3), out=PC.OUT, lock=LOCK_V2, old_session_dead=False, run=PC.launch,
          pack_zip=True, reclaim=False, here=None, machine=None, variants=None, before_v1=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    epochs, here = lock["common"]["epochs"], here or PC.init_here
    missing = v1_missing(out, epochs)
    if missing and not before_v1:
        raise SystemExit(f"Chưa đủ 18 run V1 trong {out / 'runs_aug1'} (thiếu {len(missing)}: {', '.join(missing[:4])}…). "
                         "Theo CLAUDE.md §6 chỉ train V2 sau khi đủ 18 run V1. Nhận bản V1 của máy kia trước (receive), "
                         "hoặc thêm --before-v1 nếu chủ dự án cho phép.")
    for v, k, s in jobs_v2():
        cfg = run_dir(out, v, k, s) / "config.json"
        if cfg.exists():
            bad = config_problems_v2(json.loads(cfg.read_text(encoding="utf-8")), v, k, s, lock)
            if bad:
                raise SystemExit(f"{v}/fold{k}/seed{s} có sẵn nhưng lệch khoá V2: {bad}")
    todo = [(v, k, s) for v, k, s in jobs_v2() if s in seeds and k in folds and (not variants or v in variants)
            and not PC.is_done(run_dir(out, v, k, s), epochs)]
    say(f"V2 — máy này: {len(todo)} run cần train ({', '.join(f'{v}/f{k}/s{s}' for v, k, s in todo) or 'không có'})")
    skipped = []
    for i, (v, k, s) in enumerate(todo, 1):
        rd, name = run_dir(out, v, k, s), log_name(v, k, s)
        free = shutil.disk_usage(out).free / 1e9
        say(f"\n[{i}/{len(todo)}] {name} | ổ trống {free:.0f} GB")
        if free < PC.MIN_FREE_GB:
            raise SystemExit(f"Ổ còn {free:.0f} GB, cần {PC.MIN_FREE_GB} GB")
        if PC._handed(rd, name, reclaim, skipped):
            continue
        PC._busy(out, name, old_session_dead)
        extra = []
        if (rd / "last.pt").exists():
            extra = ["--resume", str(rd / "last.pt")]
        elif (rd / "config.json").exists():
            if (rd / "history.json").exists():
                raise SystemExit(f"{name} có history nhưng không có last.pt: gửi Claude xem, đừng xoá")
            dest = out / "failed_runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(rd), str(dest))
            say(f"  lần trước bị ngắt trong epoch 1 → cất sang {dest}, train lại")
        if not extra:
            bad = sibling_problem(out, v, k, s, here)
            if bad:
                say(f"  bỏ qua {name}: {bad}. Run này phải được tạo trên máy có cùng khởi tạo")
                skipped.append(name)
                continue
        before = PC.n_epochs(rd)
        try:
            run(train_cmd(data, v, k, s, rd, lock, extra), out / "logs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.log")
        finally:
            PC.record_machine(rd, machine, before)
        if PC.n_epochs(rd) < epochs and (rd / "last.pt").exists():        # bị ngắt giữa ghi last.pt và history.json
            import torch
            hist = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)["history"]
            (rd / "history.json").write_text(json.dumps(hist, indent=2))
        bad = run_problems_v2(rd, v, k, s, lock)
        if bad or not PC.is_done(rd, epochs):
            raise SystemExit(f"{name} chưa xong hoặc lệch khoá V2: {bad}")
        PC.write_init(rd)
        bad = pair_problem(out, k, s, epochs)
        if bad:
            raise SystemExit(f"Các variant cùng fold/seed khởi tạo KHÁC nhau ({bad}): không còn so cặp. Dừng, gửi Claude log.")
        say(f"  xong → {PC.pack(rd, v, k, s, out, prefix=KIND)}" if pack_zip else "  xong")
    if skipped:
        say(f"\nĐể lại {len(skipped)} run: {', '.join(skipped)}")
    say("\nXONG phần V2 của máy này.")
    return skipped


# ---------------------------------------------------------------- refit (dòng b)
def refit_sibling_problem(out, v, k, s, here):
    for other in _refit().VARIANTS:
        rd = Path(out) / RUNS_REFIT / other / f"fold{k}" / f"seed{s}"
        pi = PC.run_init(rd) if other != v and (rd / "config.json").exists() else None
        if pi:
            mine = here(s)
            return None if pi == mine else f"{other} refit cùng fold/seed khởi tạo {pi[:12]}…, máy này cho {mine[:12]}…"
    return None


def refit(data, seeds, folds=(1, 2, 3), out=PC.OUT, lock=LOCK_V2, old_session_dead=False, run=PC.launch,
          pack_zip=True, reclaim=False, here=None, machine=None):
    """Refit base2 và sacon trên đủ 18 subject, dừng ở epoch E của run (a); model là last.pt (refit_v2/run.py)."""
    RV, out = _refit(), Path(out)
    here = here or PC.init_here
    todo, skipped = RV.jobs(out / RUNS, out / RUNS_REFIT, data, seeds, folds, lock)
    for x in skipped:
        say(f"  bỏ qua {x}")
    names = [f"{j['variant']}/f{j['fold']}/s{j['seed']} E={j['E']}" for j in todo]     # Python 3.10: không lồng cùng nháy
    say(f"Refit V2: {len(todo)} run ({', '.join(names) or 'không có'})")
    left = []
    for i, j in enumerate(todo, 1):
        v, k, s, rd = j["variant"], j["fold"], j["seed"], Path(j["out"])
        name = log_name(v, k, s, KIND_REFIT)
        say(f"\n[{i}/{len(todo)}] {name} | dừng sau epoch {j['E']}")
        if PC._handed(rd, name, reclaim, left):
            continue
        PC._busy(out, name, old_session_dead)
        if (rd / "config.json").exists() and not (rd / "last.pt").exists():
            if (rd / "history.json").exists():
                raise SystemExit(f"{name} có history nhưng không có last.pt: gửi Claude xem, đừng xoá")
            dest = out / "failed_runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(rd), str(dest))
            say(f"  lần trước bị ngắt trong epoch 1 → cất sang {dest}")
        if not (rd / "last.pt").exists():
            bad = refit_sibling_problem(out, v, k, s, here)
            if bad:
                say(f"  bỏ qua {name}: {bad}. Run này phải được tạo trên máy có cùng khởi tạo")
                left.append(name)
                continue
        before = PC.n_epochs(rd)
        try:
            run(RV.one_cmd(j, data, lock=lock), out / "logs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.log")
        finally:
            PC.record_machine(rd, machine, before)
        RV.finish(j, lock)
        PC.write_init(rd)
        say(f"  xong → {PC.pack(rd, v, k, s, out, prefix=KIND_REFIT)}" if pack_zip else "  xong")
    if left:
        say(f"\nĐể lại {len(left)} run: {', '.join(left)}")
    say("\nXONG refit V2.")
    return left


# ---------------------------------------------------------------- smoke
def smoke(data, out=PC.OUT, lock=LOCK_V2, keep=False, run=PC.launch, here=None):
    """1 epoch base2 + sacon (fold 2, seed 0): khoá đúng, hai variant cùng khởi tạo, sacon có alpha > 0. In thời gian."""
    stamp, res = time.strftime("%Y%m%d_%H%M%S"), {}
    for v in ("base2", "sacon"):
        rd = Path(out) / "smoke_v2" / f"{stamp}_{v}"
        t0 = time.time()
        text = run(train_cmd(data, v, 2, 0, rd, lock, ["--stop-after", "1"]), Path(out) / "logs" / f"smoke_v2_{rd.name}.log")
        init = re.search(r'"initial_detector_hash": "([0-9a-f]{64})"', text)
        h = json.loads((rd / "history.json").read_text())
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        problems = config_problems_v2(cfg, v, 2, 0, lock)
        if not keep:
            shutil.rmtree(rd)
        if problems:
            raise SystemExit(f"Config của smoke {v} lệch khoá V2: {problems}")
        if not init:
            raise SystemExit(f"Log smoke {v} không có initial_detector_hash: gửi Claude log")
        res[v] = dict(init=init[1], val=h[0]["val"]["macro_f1"], seconds=h[0]["seconds"], alpha=cfg.get("alpha"),
                      minutes=(time.time() - t0) / 60)
    if res["base2"]["init"] != res["sacon"]["init"]:
        raise SystemExit("base2 và sacon cùng seed khởi tạo KHÁC nhau: không còn so cặp. Gửi Claude log smoke.")
    say(f"\nSMOKE V2 OK | base2 và sacon cùng khởi tạo ({res['sacon']['init'][:12]}…) | alpha sacon = {res['sacon']['alpha']:.4g}")
    if here is not None:
        v1 = here(0)
        say(f"  khởi tạo {'TRÙNG' if v1 == res['sacon']['init'] else 'KHÁC'} detector V1 seed 0 trên máy này ({v1[:12]}…)")
    for v, r in res.items():
        say(f"  {v:>6}: val F1 epoch 1 = {r['val']:.3f} | {r['seconds'] / 60:.1f} phút/epoch | {r['minutes']:.1f} phút kể cả khởi động")
    slow = res["sacon"]["seconds"] / max(res["base2"]["seconds"], 1e-9)
    say(f"  sacon chậm hơn base2 {slow:.2f} lần" + (" — QUÁ 2 LẦN: dùng phương án dự phòng §9.4, gửi Claude" if slow > 2 else ""))
    per_run = 20 * (sum(r["seconds"] for r in res.values()) / 2) / 3600
    say(f"Ước tính khoảng {per_run:.1f} giờ/run; 45 run khoảng {45 * per_run:.0f} giờ trên máy này")
    return res


# ---------------------------------------------------------------- tiến độ
def progress(out=PC.OUT, lock=LOCK_V2, now=None):
    out, now = Path(out), time.time() if now is None else now
    n_ep = lock["common"]["epochs"]
    hist = {(v, k, s): PC._hist(run_dir(out, v, k, s)) for v, k, s in jobs_v2()}
    secs = [r.get("seconds") for h in hist.values() for r in h]
    sec = PC._mean(secs, 210.)
    logs = list((out / "logs").glob("*.log"))
    items = []
    for (v, k, s), h in hist.items():
        done = min(len(h), n_ep)
        log = PC._latest_log(out, log_name(v, k, s), logs) if done < n_ep else None
        live = log is not None and now - log.stat().st_mtime < PC.LIVE_MIN * 60
        got = done + (PC._in_epoch(log, done) if live else 0.)
        items.append(dict(name=f"{v}/fold{k}/seed{s}", done=got, finished=done >= n_ep, live=live, epoch=done + 1,
                          left=(n_ep - got) * sec + (PC.RUN_OVERHEAD if done < n_ep else 0.)))
    total = len(items) * n_ep
    pct = 100 * sum(i["done"] for i in items) / total
    left = sum(i["left"] for i in items)
    cur = next((i for i in items if i["live"]), None)
    lines = [f"TIẾN ĐỘ V2 — cập nhật {PC._clock(now)}",
             f"  V2  {PC._bar(pct)} {pct:5.1f}%  {sum(i['finished'] for i in items):>2}/{len(items)} run xong  "
             f"còn ~{left / 3600:.1f} giờ, xong ~{PC._clock(now + left)}"]
    if cur:
        lines.append(f"  Đang chạy: {cur['name']} — epoch {cur['epoch']}/{n_ep} — run xong ~{PC._clock(now + cur['left'])}")
    say("\n".join(lines))
    return dict(pct=pct, left=left, current=cur)


def status(out=PC.OUT, lock=LOCK_V2):
    for v, k, s in jobs_v2():
        rd = run_dir(out, v, k, s)
        st = "xong" if PC.is_done(rd, lock["common"]["epochs"]) else (f"{PC.n_epochs(rd)} epoch" if rd.exists() else "-")
        rf = Path(out) / RUNS_REFIT / v / f"fold{k}" / f"seed{s}"
        extra = " | refit xong" if _done(KIND_REFIT, rf, 0) else (f" | refit {PC.n_epochs(rf)} epoch" if rf.exists() else "")
        say(f"{v:>13}/fold{k}/seed{s}: {st}{extra}")


# ---------------------------------------------------------------- CLI
def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mf = sub.add_parser("manifest")
    mf.add_argument("--data", required=True)
    mf.add_argument("--labels", required=True, help="thư mục ActionUnit_Labels gốc (chỉ đọc)")
    for name in ("check", "smoke", "train", "refit"):
        sub.add_parser(name).add_argument("--data", required=True)
    sub.choices["smoke"].add_argument("--keep", action="store_true")
    for name in ("train", "refit"):
        tr = sub.choices[name]
        tr.add_argument("--seeds", type=int, nargs="+", required=True, choices=(0, 1, 2))
        tr.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3], choices=(1, 2, 3))
        tr.add_argument("--old-session-dead", action="store_true")
        tr.add_argument("--no-pack", action="store_true")
        tr.add_argument("--reclaim", action="store_true")
    tr = sub.choices["train"]
    tr.add_argument("--variants", nargs="+", choices=list(VARIANTS_V2))
    tr.add_argument("--before-v1", action="store_true", help="train V2 khi chưa đủ 18 run V1 (chỉ khi chủ dự án cho phép)")
    w = sub.add_parser("progress")
    w.add_argument("--watch", type=int, default=0)
    sub.add_parser("status")
    sd = sub.add_parser("send")
    sd.add_argument("--dest")
    sd.add_argument("--complete", choices=("zip", "stub"), default="zip")
    sd.add_argument("--work")
    sd.add_argument("--old-session-dead", action="store_true")
    rv = sub.add_parser("receive")
    rv.add_argument("--src")
    rv.add_argument("--work")
    for q in sub.choices.values():
        q.add_argument("--out", default=str(PC.OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "manifest":
        manifest(a.data, a.labels)
    elif a.cmd == "check":
        check(a.data, out=out)
    elif a.cmd == "smoke":
        check(a.data, out=out)
        smoke(a.data, out=out, keep=a.keep, here=PC.init_here)
    elif a.cmd == "train":
        got = check(a.data, out=out)
        train(a.data, a.seeds, a.folds, out=out, old_session_dead=a.old_session_dead, pack_zip=not a.no_pack,
              reclaim=a.reclaim, machine=(got.get("gpu") or {}).get("name"), variants=a.variants,
              before_v1=a.before_v1)
    elif a.cmd == "refit":
        got = check(a.data, out=out)
        refit(a.data, a.seeds, a.folds, out=out, old_session_dead=a.old_session_dead, pack_zip=not a.no_pack,
              reclaim=a.reclaim, machine=(got.get("gpu") or {}).get("name"))
    elif a.cmd == "progress":
        while True:
            progress(out)
            if a.watch <= 0:
                break
            time.sleep(a.watch)
    elif a.cmd == "send":
        PC.send(out=out, dest=a.dest, complete=a.complete, lock=LOCK_V2, work=a.work,
                old_session_dead=a.old_session_dead, proto=PROTO_V2)
    elif a.cmd == "receive":
        PC.receive(a.src or out / "nhan", out=out, lock=LOCK_V2, work=a.work, proto=PROTO_V2)
    else:
        status(out)


if __name__ == "__main__":
    main()
