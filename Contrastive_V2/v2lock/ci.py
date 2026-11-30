"""CI V2 trên outer test (đề cương §9.6, khoá 30/11). Chạy MỘT lần, cùng lần mở test với V1.

  python -m v2lock.ci --runs <Sym>/runs_v2 --check-only                                   # KHÔNG đọc test
  python -m v2lock.ci --runs <Sym>/runs_v2 --output <Sym>/contrast_ci_v2/summary.json [--runs-v1 <Sym>/runs_aug1]

- P1 `sacon − base2`: phán quyết như §6 (mean Δ > 0, CI95 trên 0 ở ≥ 2/3 seed, Δ > 0 ở cả 3 seed); cùng phép bootstrap
  và cùng hàm với so sánh V1 (`contrast_ci`): resample subject trong từng fold, 2000 lần, hai variant dùng chung trọng số.
- S1 `base2 − base2_argmax`, S2 `base2 − base2_noexpr`, S3 `sacon − iat`: chỉ báo Δ từng seed, mean ± SD, CI; không phán quyết.
- S4 `sacon − full (V1)`: chỉ mô tả (sampler khác nên không ghép cặp), khi có --runs-v1.
- P2 `R0 − C0` trên `sacon` do `stage2_decoder.summarize` tính trên kết quả Tầng 2 của runs_v2 (không ở đây).
Chỉ đọc file test khi đủ 45 run đúng khoá V2 VÀ đủ 45 bộ dự đoán test. Cần cwd hoặc sys.path có Contrastive_V1 và Contrastive_V2.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from stage2_decoder.contrast_ci import BOOT_SEED, LOCK as LOCK_V1, N_BOOT, contrast_verdict, load_run
from stage2_decoder.core import AU_NAMES, digest
from stage2_decoder.summarize import fold_mean_boot

from . import FOLDS, LOCK_V2, SEEDS, VARIANTS_V2, jobs_v2, run_problems_v2

COMPARISONS = [("P1", "sacon", "base2", True), ("S1", "base2", "base2_argmax", False),
               ("S2", "base2", "base2_noexpr", False), ("S3", "sacon", "iat", False)]


def run_dir(runs, v, k, s):
    return Path(runs) / v / f"fold{k}" / f"seed{s}"


def check_runs(runs, lock=LOCK_V2):
    return [f"{v}/fold{k}/seed{s}: {p}" for v, k, s in jobs_v2() for p in run_problems_v2(run_dir(runs, v, k, s), v, k, s, lock)]


def missing_test(runs):
    """Chỉ kiểm file có tồn tại, không mở."""
    return [f"{v}/fold{k}/seed{s}/evaluation/{name}" for v, k, s in jobs_v2()
            for name in ("test_metrics.json", "test_predictions.npz")
            if not (run_dir(runs, v, k, s) / "evaluation" / name).exists()]


def check_pairing(data, n_subjects):
    """Mọi variant cùng fold/seed: cùng frame, cùng nhãn, cùng hash khởi tạo; mỗi subject test đúng một fold."""
    first = next(iter(VARIANTS_V2))
    for k in FOLDS:
        ref = data[(first, k, SEEDS[0])]
        if len(ref["subjects"]) != n_subjects:
            raise ValueError(f"fold{k}: cần {n_subjects} subject test")
        for s in SEEDS:
            inits = {data[(v, k, s)]["init"] for v in VARIANTS_V2}
            if len(inits) != 1:
                raise ValueError(f"fold{k}/seed{s}: các variant khác trọng số khởi tạo")
            for v in VARIANTS_V2:
                for key in ("labels", "paths", "frame_subjects"):
                    if not np.array_equal(data[(v, k, s)][key], ref[key]):
                        raise ValueError(f"{v}/fold{k}/seed{s}: {key} không ghép cặp được")
    every = [u for k in FOLDS for u in data[(first, k, SEEDS[0])]["subjects"]]
    if len(every) != len(set(every)):
        raise ValueError("Một subject nằm trong test của hơn một fold")


def compare(data, cand, base, idx, n_boot=N_BOOT):
    per_seed = []
    for s in SEEDS:
        by_fold = {v: np.array([data[(v, k, s)]["per_au"] for k in FOLDS]) for v in (base, cand)}
        pair = {("pair", k, s): dict(counts={v: data[(v, k, s)]["counts"] for v in (base, cand)}) for k in FOLDS}
        rng = np.random.default_rng([BOOT_SEED, s] if idx == 0 else [BOOT_SEED, s, idx])
        boot = 100 * fold_mean_boot(pair, "pair", s, FOLDS, cand, base, n_boot, rng)
        diff = 100 * (by_fold[cand] - by_fold[base])
        per_seed.append(dict(seed=s, base=float(100 * by_fold[base].mean()), cand=float(100 * by_fold[cand].mean()),
                             delta_pp=float(diff.mean()), ci_lo=float(np.percentile(boot, 2.5)),
                             ci_hi=float(np.percentile(boot, 97.5)), p_gt0=float((boot > 0).mean()),
                             delta_by_fold=diff.mean(1).tolist(), delta_by_au=diff.mean(0).tolist()))

    def mean_sd(key):
        x = [r[key] for r in per_seed]
        return dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)))
    return dict(per_seed=per_seed, base=mean_sd("base"), cand=mean_sd("cand"), delta=mean_sd("delta_pp"),
                seeds_ci_above_0=sum(r["ci_lo"] > 0 for r in per_seed),
                seeds_delta_above_0=sum(r["delta_pp"] > 0 for r in per_seed))


def describe_v1(data, runs_v1):
    """S4: sacon (V2) so với full (V1), không ghép cặp: chỉ hiệu trung bình 3 fold theo seed."""
    out = []
    for s in SEEDS:
        v1 = [load_run(run_dir(runs_v1, "full", k, s), "full", k, s)["per_au"].mean() for k in FOLDS]
        v2 = [data[("sacon", k, s)]["per_au"].mean() for k in FOLDS]
        out.append(dict(seed=s, sacon=float(100 * np.mean(v2)), full_v1=float(100 * np.mean(v1)),
                        delta_pp=float(100 * (np.mean(v2) - np.mean(v1)))))
    return dict(note="không ghép cặp (sampler, nhãn giả khác nhau): chỉ mô tả, không CI", per_seed=out)


def build_report(data, runs_v1=None, n_boot=N_BOOT):
    rep = dict(split="test", folds=list(FOLDS), seeds=list(SEEDS), n_boot=n_boot, boot_seed=BOOT_SEED, au_names=AU_NAMES,
               registration="De_cuong_nghien_cuu.md §9, khoá 30/11/2026",
               note="CI chỉ gồm dao động giữa subject test, không gồm dao động giữa các lần train", comparisons={})
    for idx, (code, cand, base, primary) in enumerate(COMPARISONS):
        r = dict(compare(data, cand, base, idx, n_boot), comparison=f"{cand}-{base}", primary=primary)
        if primary:
            r.update(verdict=contrast_verdict(r["per_seed"]),
                     rule="mean Δ > 0, CI95 nằm trên 0 ở >= 2/3 seed, và Δ > 0 ở cả 3 seed")
        rep["comparisons"][code] = r
    if runs_v1:
        rep["comparisons"]["S4"] = describe_v1(data, runs_v1)
    rep["checkpoints"] = {f"{v}/fold{k}/seed{s}": dict(sha256=d["checkpoint"], selected=d["selected"])
                          for (v, k, s), d in data.items()}
    rep["code_sha256"] = {"v2lock/ci.py": digest(Path(__file__))}
    return rep


def show(rep):
    print("TEST MACRO-F1 (%) V2, mean 3 fold; CI95 bootstrap theo subject")
    for code, r in rep["comparisons"].items():
        if code == "S4":
            print("S4 sacon − full (V1), chỉ mô tả: " + ", ".join(f"seed{x['seed']} {x['delta_pp']:+.2f}" for x in r["per_seed"]))
            continue
        print(f"{code} {r['comparison']}" + (" [CHÍNH]" if r["primary"] else " [ablation, không phán quyết]"))
        for x in r["per_seed"]:
            print(f"   seed{x['seed']}: {x['base']:.2f} → {x['cand']:.2f}  Δ {x['delta_pp']:+.2f}  "
                  f"CI [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}]  P(Δ>0) {x['p_gt0']:.2f}")
        d = r["delta"]
        tail = f" → {r['verdict']}" if r["primary"] else ""
        print(f"   Δ {d['mean']:+.2f} ± {d['sd']:.2f} | CI trên 0 ở {r['seeds_ci_above_0']}/3 seed | "
              f"Δ > 0 ở {r['seeds_delta_above_0']}/3 seed{tail}")


def main(argv=None, lock=LOCK_V2, n_subjects=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--runs-v1", help="runs_aug1, để báo S4 (chỉ mô tả)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="kiểm đủ 45 run đúng khoá V2; không đọc file test")
    mode.add_argument("--output", help="file JSON kết quả; không bao giờ ghi đè")
    args = ap.parse_args(argv)
    if args.output and Path(args.output).exists():
        raise SystemExit(f"Đã có {args.output}: so sánh V2 chỉ chạy một lần, không ghi đè.")
    problems = check_runs(args.runs, lock)
    if problems:
        raise SystemExit(f"CHƯA sẵn sàng ({len(problems)} lỗi), không đọc file test nào:\n  " + "\n  ".join(problems))
    if args.check_only:
        print(f"OK: đủ {len(jobs_v2())} run V2 đúng khoá. Không đọc file test nào.")
        return None
    missing = missing_test(args.runs)
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} file dự đoán test, không đọc file test nào:\n  " + "\n  ".join(missing))
    data = {(v, k, s): load_run(run_dir(args.runs, v, k, s), v, k, s) for v, k, s in jobs_v2()}
    check_pairing(data, n_subjects or LOCK_V1["test_subjects"])
    rep = build_report(data, args.runs_v1)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    show(rep)
    print(f"[SAVED] {out}")
    return rep


if __name__ == "__main__":
    main()
