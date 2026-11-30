"""Dữ liệu V2 (đề cương §9.3, §9.8): manifest V2, dataset fit có subject + 4 AU thêm, sampler P×K theo subject.

Manifest V2 (`splits_v2_v2/fold{k}.json`) KHÔNG thay manifest `splits_v2`: nó gắn thêm vào đúng các frame fit của
manifest gốc nhãn AU5/AU15/AU17/AU20 (chỉ để tạo nhãn biểu cảm giả). Val và test không có nhãn thêm nào.

  python v2_data.py --base-dir <Sym>/splits_v2 --data-root <DISFA> --labels <DISFA>/ActionUnit_Labels \
      --output <Sym>/splits_v2_v2
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

import v2_common as C
from experiment_data import AU_NAMES, ExperimentFrames, digest, load_manifest, read_partition

SCHEMA = "disfa-v2-extra-au/1"


def read_au(labels_root, subject, au):
    """Nhãn nhị phân (intensity ≥ 2) của một AU cho mọi frame của subject; dòng t ứng với ảnh SNxxx/t.png."""
    rows = [line.split(",") for line in (Path(labels_root) / subject / f"{subject}_au{au}.txt").read_text().split()]
    frames = [int(r[0]) for r in rows]
    if frames != list(range(1, len(frames) + 1)):
        raise ValueError(f"{subject} AU{au}: số frame không liên tục từ 1")
    return np.array([int(r[1]) >= 2 for r in rows], dtype=np.uint8)


def frame_index(path):
    subject, name = path.split("/")
    return subject, int(name.split(".")[0])


def make_manifest_v2(base_path, data_root, labels_root):
    """Nhãn 4 AU thêm cho mọi frame fit, kiểm chéo 8 AU với list đang dùng (lệch một frame là dừng)."""
    m = load_manifest(base_path, data_root)
    paths, labels, _ = read_partition(data_root, m["fold"], "train")
    cache, extra = {}, []
    for i in m["fit_indices"]:
        subject, t = frame_index(paths[i])
        if subject not in cache:
            cache[subject] = {au: read_au(labels_root, subject, au) for au in C.ALL_AUS}
        lab = cache[subject]
        if [int(lab[au][t]) for au in AU_NAMES] != labels[i].astype(int).tolist():
            raise ValueError(f"{paths[i]}: nhãn 8 AU trong ActionUnit_Labels khác list đang dùng")
        extra.append(sum(int(lab[au][t]) << b for b, au in enumerate(C.EXTRA_AUS)))
    return dict(schema=SCHEMA, fold=m["fold"], base_manifest=Path(base_path).name, base_manifest_hash=digest(base_path),
                extra_aus=C.EXTRA_AUS, n_fit=len(extra), extra_fit="".join(f"{v:x}" for v in extra))


def load_manifest_v2(v2_path, base_path, data_root):
    """Trả (manifest gốc đã kiểm, mảng (N_fit, 4) nhãn AU thêm theo đúng thứ tự fit_indices)."""
    mv = json.loads(Path(v2_path).read_text(encoding="utf-8"))
    if mv.get("schema") != SCHEMA or mv["extra_aus"] != C.EXTRA_AUS:
        raise ValueError("Manifest V2 sai định dạng")
    if digest(base_path) != mv["base_manifest_hash"]:
        raise ValueError("Manifest V2 được tạo từ một manifest gốc khác")
    m = load_manifest(base_path, data_root)
    if m["fold"] != mv["fold"] or len(mv["extra_fit"]) != len(m["fit_indices"]) or mv["n_fit"] != len(m["fit_indices"]):
        raise ValueError("Manifest V2 không khớp fold hoặc số frame fit")
    codes = np.array([int(c, 16) for c in mv["extra_fit"]], dtype=np.uint8)
    extra = ((codes[:, None] >> np.arange(len(C.EXTRA_AUS))) & 1).astype(np.float32)
    return m, extra


class FitFramesV2(ExperimentFrames):
    """Frame fit của V1 (cùng aug mạnh) trả thêm nhãn 4 AU thêm và chỉ số subject (0..S−1, theo fit_subjects)."""

    def __init__(self, root, manifest, extra, crop_size=224):
        super().__init__(root, manifest, "fit", crop_size)
        if len(extra) != len(self.paths):
            raise ValueError("Nhãn AU thêm không khớp số frame fit")
        self.extra = np.asarray(extra, dtype=np.float32)
        self.subjects = sorted(manifest["fit_subjects"])
        index = {s: k for k, s in enumerate(self.subjects)}
        self.subject_index = np.array([index[p.split("/")[0]] for p in self.paths], dtype=np.int64)

    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, y, torch.from_numpy(self.extra[i].copy()), torch.tensor(self.subject_index[i])


class SubjectPKSampler(Sampler):
    """Mỗi batch P subject khác nhau × K frame lấy đều trong subject (D3). Số batch mỗi epoch bằng ⌈N / (P·K)⌉
    như V1. Chỉ phụ thuộc seed, nên mọi variant cùng fold/seed/epoch thấy cùng thứ tự frame."""

    def __init__(self, subject_index, p=4, k=8, n_batches=None, seed=0):
        self.groups = [np.flatnonzero(np.asarray(subject_index) == s) for s in range(int(np.max(subject_index)) + 1)]
        if len(self.groups) < p:
            raise ValueError(f"Cần ít nhất {p} subject, có {len(self.groups)}")
        self.p, self.k, self.seed = p, k, int(seed)
        self.n_batches = n_batches or math.ceil(len(subject_index) / (p * k))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_batches):
            batch = []
            for s in rng.choice(len(self.groups), self.p, replace=False):
                g = self.groups[s]
                batch += rng.choice(g, self.k, replace=len(g) < self.k).tolist()
            yield batch


def loader_v2(dataset, workers, seed, p=4, k=8):
    sampler = SubjectPKSampler(dataset.subject_index, p, k, seed=seed)
    g = torch.Generator().manual_seed(int(seed))              # hạt giống worker/aug, độc lập với khởi tạo
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers, generator=g,
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", required=True, help="thư mục splits_v2 (fold1..3.json)")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--labels", required=True, help="thư mục ActionUnit_Labels gốc (SNxxx/SNxxx_auN.txt)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 3):
        mv = make_manifest_v2(Path(a.base_dir) / f"fold{k}.json", a.data_root, a.labels)
        target = out / f"fold{k}.json"
        if target.exists() and json.loads(target.read_text(encoding="utf-8")) != mv:
            raise FileExistsError(f"Không ghi đè manifest V2 khác nội dung: {target}")
        target.write_bytes(json.dumps(mv, indent=2).encode("utf-8"))     # LF trên mọi hệ điều hành: hash khớp khoá
        ex = np.array([[(int(c, 16) >> b) & 1 for b in range(4)] for c in mv["extra_fit"]])
        print(f"{target}: {mv['n_fit']} frame fit | dương " + ", ".join(
            f"AU{au} {int(ex[:, b].sum())}" for b, au in enumerate(C.EXTRA_AUS)))


if __name__ == "__main__":
    main()
