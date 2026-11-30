"""Lần mở outer test DUY NHẤT cho V1 và V2 (CLAUDE.md §6–§7 mục 8; đề cương §6 và §9). Chạy trên Colab: GPU, ảnh trong /content.

  python -m stage2_decoder.open_test --sym <MyDrive/Sym> --data <DATA> --check-only     # bước 0, KHÔNG đọc test
  python -m stage2_decoder.open_test --sym <MyDrive/Sym> --data <DATA> --commit <git>   # mở test

0. Kiểm đủ (thiếu là dừng, không đọc file test nào): 18 run V1 + 18 refit V1, 45 run V2 + 18 refit V2, đúng khoá; mỗi refit
   dừng đúng ở epoch E và làm từ lịch sử hiện tại của run (a); manifest splits_v2 và refit (<DATA>/refit_v2, do
   `train_v2_run.py manifest` sinh, dùng chung cho refit V1 và V2) trùng khoá.
1. Ghi dấu <Sym>/TEST_OPENED.json đúng một lần. Chạy lại chỉ làm tiếp bước còn dở (mọi bước bỏ qua phần đã có), không mở lại.
2. Dòng (a): `run_all` (evaluate val + test bằng best.pt, Tầng 2, summarize) — V1 → <Sym>/stage2_v2, V2 → <Sym>/stage2_v2_v2.
3. CI Tầng 1: `contrast_ci` (V1: full − baseline) và `v2lock.ci` (V2: sacon − base2 + ablation), mỗi file ghi một lần.
4. Dòng (b): evaluate test `last.pt` của refit; Tầng 2 với λ, ngưỡng C1 và bảng luật của run (a) (`decode_fixed`); summarize.
5. Báo cáo <Sym>/reports/test_opening.json: macro-F1 test C0 / R0 của dòng (a) và (b) cạnh mốc 63.0 (chỉ dòng b đặt cạnh 63.0).
"""
import argparse
import json
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
for p in (CODE, REPO / "Contrastive_V2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from refit import run as R1  # noqa: E402
from stage2_decoder import contrast_ci as CI1  # noqa: E402
from stage2_decoder.core import digest  # noqa: E402

V1_VARIANTS, V2_VARIANTS = ("baseline", "full"), ("base2", "sacon", "base2_argmax", "base2_noexpr", "iat")
REFIT_V1, REFIT_V2 = ("baseline", "full"), ("base2", "sacon")
PAPER = 62.94                                                     # SymGraphAU ResNet-50, DISFA (CONTEXT.md §2)


def sets(sym, data):
    """Mỗi bộ: run (a), refit, variants, variants refit, thư mục Tầng 2, manifest refit theo fold.
    Manifest refit của V1 và V2 là cùng một file: `refit.run.derive` của splits_v2, do `train_v2_run.py manifest` ghi
    vào <DATA>/refit_v2/manifests (hash = refit_manifests trong khoá, trùng manifest_hash của mọi run refit V1)."""
    sym, data = Path(sym), Path(data)
    refit_manifest = lambda k: data / "refit_v2" / "manifests" / f"fold{k}.json"  # noqa: E731
    return [dict(name="V1", runs=sym / "runs_aug1", refit=sym / "runs_refit1", variants=V1_VARIANTS,
                 refit_variants=REFIT_V1, stage2=sym / "stage2_v2", refit_manifest=refit_manifest),
            dict(name="V2", runs=sym / "runs_v2", refit=sym / "runs_refit_v2", variants=V2_VARIANTS,
                 refit_variants=REFIT_V2, stage2=sym / "stage2_v2_v2", refit_manifest=refit_manifest)]


def refit_problems(s, v, k, seed, lock_v1, lock_v2):
    """Một run refit: đủ E epoch, đúng khoá (manifest refit), làm từ đúng lịch sử của run (a) hiện tại."""
    from refit_v2 import run as RV
    from v2lock import config_problems_v2
    rd = Path(s["refit"]) / v / f"fold{k}" / f"seed{seed}"
    run_a = Path(s["runs"]) / v / f"fold{k}" / f"seed{seed}"
    if not ((rd / "refit.json").exists() and (rd / "last.pt").exists() and (rd / "config.json").exists()):
        return ["chưa xong (thiếu refit.json, last.pt hoặc config.json)"]
    rec = json.loads((rd / "refit.json").read_text(encoding="utf-8"))
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    if s["name"] == "V1":
        bad = CI1.config_problems(cfg, v, k, seed, dict(lock_v1, manifests={**lock_v1["manifests"],
                                                                            k: lock_v2["refit_manifests"][k]}))
    else:
        bad = config_problems_v2(cfg, v, k, seed, RV.refit_lock(lock_v2, k))
    if rec.get("model") != "last.pt" or R1.n_epochs(rd) != rec.get("E"):
        bad.append(f"refit.json lệch run: model {rec.get('model')}, E {rec.get('E')}, history {R1.n_epochs(rd)} epoch")
    if (run_a / "history.json").exists():
        if rec.get("source_history_sha256") != R1.sha256(run_a / "history.json"):
            bad.append("refit làm từ lịch sử khác của run (a) (history.json đã đổi): refit lại")
        elif rec.get("E") != R1.selected_epoch(run_a):
            bad.append(f"E = {rec.get('E')} khác epoch run (a) chọn ({R1.selected_epoch(run_a)})")
    return bad


def readiness(sym, data, lock_v1=None, lock_v2=None):
    """Mọi điều kiện của bước 0. Không mở file test nào."""
    from v2lock import LOCK_V2, ci as CI2
    lock_v1, lock_v2 = lock_v1 or CI1.LOCK, lock_v2 or LOCK_V2
    problems = []
    problems += [f"V1 {x}" for x in CI1.check_runs(Path(sym) / "runs_aug1", lock_v1)]
    problems += [f"V2 {x}" for x in CI2.check_runs(Path(sym) / "runs_v2", lock_v2)]
    for k in (1, 2, 3):
        for f, want in ((Path(data) / "splits_v2" / f"fold{k}.json", lock_v1["manifests"][k]),
                        (Path(data) / "refit_v2" / "manifests" / f"fold{k}.json", lock_v2["refit_manifests"][k]),
                        (Path(data) / "refit_v2" / "manifests_v2" / f"fold{k}.json", lock_v2["refit_manifests_v2"][k])):
            if not f.exists() or digest(f) != want:
                problems.append(f"manifest {f} thiếu hoặc khác khoá (chạy `train_v2_run.py manifest` trước)")
    for s in sets(sym, data):
        for v in s["refit_variants"]:
            for k in (1, 2, 3):
                for seed in (0, 1, 2):
                    tag = f"{s['name']} refit {v}/fold{k}/seed{seed}"
                    problems += [f"{tag}: {b}" for b in refit_problems(s, v, k, seed, lock_v1, lock_v2)]
    return problems


def mark_opened(sym, commit):
    """Dấu mở test: ghi một lần; trả (dấu, mới ghi hay đã có)."""
    f = Path(sym) / "TEST_OPENED.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8")), False
    rec = dict(opened_at=time.strftime("%Y-%m-%d %H:%M:%S"), commit=commit,
               note="Lần mở outer test duy nhất cho V1 + V2; mọi lần chạy sau chỉ hoàn tất các bước còn dở.")
    with f.open("x", encoding="utf-8") as h:
        json.dump(rec, h, indent=2, ensure_ascii=False)
    return rec, True


def step_a(sym, data, splits):
    from stage2_decoder import run_all
    for s in sets(sym, data):
        print(f"\n== Dòng (a) {s['name']}: evaluate test + Tầng 2", flush=True)
        run_all.main(["--runs", str(s["runs"]), "--splits", str(splits), "--data-root", str(data),
                      "--output", str(s["stage2"]), "--variants", *s["variants"]])


def step_ci(sym):
    from v2lock import ci as CI2
    out1, out2 = Path(sym) / "contrast_ci" / "summary.json", Path(sym) / "contrast_ci_v2" / "summary.json"
    if not out1.exists():
        CI1.main(["--runs", str(Path(sym) / "runs_aug1"), "--output", str(out1)])
    if not out2.exists():
        CI2.main(["--runs", str(Path(sym) / "runs_v2"), "--output", str(out2), "--runs-v1", str(Path(sym) / "runs_aug1")])
    return out1, out2


def step_b(sym, data, splits, evaluate=None):
    from stage2_decoder import summarize
    from stage2_decoder.decode_fixed import decode_fixed
    if evaluate is None:
        from refit.test_eval import evaluate_refit as evaluate
    for s in sets(sym, data):
        print(f"\n== Dòng (b) {s['name']}: evaluate test last.pt của refit + Tầng 2 λ cố định", flush=True)
        for v in s["refit_variants"]:
            for k in (1, 2, 3):
                for seed in (0, 1, 2):
                    rd = Path(s["refit"]) / v / f"fold{k}" / f"seed{seed}"
                    evaluate(rd, data, s["refit_manifest"](k))
                    decode_fixed(rd, Path(s["stage2"]) / "results" / v / f"fold{k}" / f"seed{seed}" / "decode_summary.json",
                                 Path(s["stage2"]) / "rules" / f"fold{k}", Path(splits) / f"fold{k}.json", data,
                                 Path(s["stage2"]) / "results_refit")
        summarize.main(["--results", str(Path(s["stage2"]) / "results_refit"), "--variants", *s["refit_variants"],
                        "--output", str(Path(s["stage2"]) / "summary_refit.json")])


def report(sym, data):
    out = Path(sym) / "reports" / "test_opening.json"
    rep = dict(paper_resnet50=PAPER, note="Chỉ dòng (b) đặt cạnh 63.0; dòng (a) (inner val, 15 subject train) là kết quả chính.",
               lines={})
    for s in sets(sym, data):
        for line, f in (("a", Path(s["stage2"]) / "summary.json"), ("b", Path(s["stage2"]) / "summary_refit.json")):
            if not f.exists():
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            for v, r in d["per_variant"].items():
                rep["lines"][f"{s['name']}/{v}/({line})"] = {m: dict(mean=r["methods"][m]["mean"], sd=r["methods"][m]["sd"])
                                                            for m in ("C0", "R0")} | dict(R0_C0=r["verdict"])
    for name, f in (("V1 full − baseline", Path(sym) / "contrast_ci" / "summary.json"),
                    ("V2 sacon − base2", Path(sym) / "contrast_ci_v2" / "summary.json")):
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            rep[name] = d["verdict"] if "verdict" in d else d["comparisons"]["P1"]["verdict"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTEST MACRO-F1 (%) — mốc SymGraphAU ResNet-50: {PAPER} (chỉ so với dòng b)")
    for key, r in rep["lines"].items():
        sd = lambda x: f" ± {x:.2f}" if x is not None else ""  # noqa: E731
        print(f"  {key:<28} C0 {r['C0']['mean']:6.2f}{sd(r['C0']['sd'])} | R0 {r['R0']['mean']:6.2f}{sd(r['R0']['sd'])}"
              f" | R0 − C0: {r['R0_C0']}")
    for name in ("V1 full − baseline", "V2 sacon − base2"):
        if name in rep:
            print(f"  {name}: {rep[name]}")
    print(f"[SAVED] {out}")
    return rep


def main(argv=None, steps=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sym", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", help="mặc định <DATA>/splits_v2")
    ap.add_argument("--commit", default="?")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    splits = Path(a.splits or Path(a.data) / "splits_v2")
    steps = steps or dict(readiness=readiness, a=step_a, ci=step_ci, b=step_b, report=report)
    problems = steps["readiness"](a.sym, a.data)
    if problems:
        raise SystemExit(f"CHƯA đủ điều kiện mở test ({len(problems)} lỗi), không đọc file test nào:\n  "
                         + "\n  ".join(problems[:60]) + ("\n  ..." if len(problems) > 60 else ""))
    if a.check_only:
        print("OK: đủ điều kiện mở test (V1 18 + 18 refit, V2 45 + 18 refit). Chưa đọc file test nào.")
        return None
    rec, new = mark_opened(a.sym, a.commit)
    print(("MỞ TEST lần đầu: " if new else "Test đã mở lúc ") + rec["opened_at"]
          + ("" if new else " — chỉ hoàn tất các bước còn dở"), flush=True)
    steps["a"](a.sym, a.data, splits)
    steps["ci"](a.sym)
    steps["b"](a.sym, a.data, splits)
    return steps["report"](a.sym, a.data)


if __name__ == "__main__":
    main()
