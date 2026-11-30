"""Chung cho V2 (đề cương §9, khoá 30/11). V2 import V1 nhưng KHÔNG sửa file nào của V1.

V1 nạp trọng số ImageNet bằng đường dẫn tương đối 'checkpoints/...', nên mọi lệnh V2 chạy với cwd = Contrastive_V1
(train_v2.main tự chuyển sau khi đã đổi mọi đường dẫn tham số sang tuyệt đối).
"""
import sys
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent
V1_ROOT = V2_ROOT.parent / "Contrastive_V1"
if str(V1_ROOT) not in sys.path:
    sys.path.insert(0, str(V1_ROOT))
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from experiment_data import AU_NAMES, digest  # noqa: E402

EXPR_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Disgust", "Neutral"]   # cùng thứ tự với V1 (M_AE)
NEUTRAL = EXPR_NAMES.index("Neutral")
EXTRA_AUS = [5, 15, 17, 20]          # 4 AU DISFA có nhãn nhưng không đánh giá; chỉ dùng để tạo nhãn giả trên fit
ALL_AUS = sorted(AU_NAMES + EXTRA_AUS)


def source_files_v2():
    """Hash của mọi file V2 (cấp gốc) cộng toàn bộ phần V1 mà khoá V1 đã hash (V2 import chúng)."""
    from train_contrastive import source_files as v1_source_files
    out = {f"Contrastive_V2/{p.name}": digest(p) for p in sorted(V2_ROOT.glob("*.py"))}
    out.update({f"Contrastive_V1/{k}": v for k, v in v1_source_files().items()})
    return out
