"""Nhãn biểu cảm giả (đề cương §9.3, khoá 30/11/2026).

Bảng nguyên mẫu dựng theo quy tắc cố định, không chỉnh tay:
- AU chính `P_e` = nguyên mẫu EMFACS/FACSAID của biểu cảm e, giữ các AU DISFA có nhãn (12 AU);
- AU phụ `S_e` = AU (nguyên mẫu hoặc biến thể) trong Du, Tao & Martinez (PNAS 2014) Table 1, giữ AU DISFA, bỏ AU đã ở `P_e`.

Quy tắc V2, với A là tập AU bật trong 12 AU:
- A rỗng → Neutral;
- c_e = |P_e ∩ A| / |P_e|; s_e = c_e + 0.25 · |S_e ∩ A| / |S_e|;
- max_e c_e < 0.5 → frame mơ hồ, không tính L_we;
- còn lại → nhãn mềm chia đều cho các e có s_e bằng max.
Quy tắc V1 (`v1_targets`, cho variant `base2_argmax`) giữ đúng train_contrastive: argmax(Y_a · M_AE), không AU → Neutral.
"""
import torch

import v2_common as C
from experiment_data import AU_NAMES

PRIMARY = {"Angry": (4, 5), "Fear": (1, 2, 4, 5, 20, 26), "Happy": (6, 12), "Sad": (1, 4, 15),
           "Surprise": (1, 2, 5, 26), "Disgust": (9, 15, 17)}
SECONDARY = {"Angry": (17,), "Fear": (25,), "Happy": (25,), "Sad": (6, 17), "Surprise": (25,), "Disgust": (4,)}
SECONDARY_WEIGHT, MIN_COVER, TOL = 0.25, 0.5, 1e-6
EMOTIONS = C.EXPR_NAMES[:C.NEUTRAL]


def _coverage_matrix(table):
    """(12 AU, 6 biểu cảm): 1/|tập| ở các AU thuộc tập, để y @ M ra đúng tỷ lệ phủ."""
    m = torch.zeros(len(C.ALL_AUS), len(EMOTIONS))
    for j, e in enumerate(EMOTIONS):
        for au in table[e]:
            m[C.ALL_AUS.index(au), j] = 1.0 / len(table[e])
    return m


P_MATRIX, S_MATRIX = _coverage_matrix(PRIMARY), _coverage_matrix(SECONDARY)
_COLUMNS = [AU_NAMES.index(a) if a in AU_NAMES else len(AU_NAMES) + C.EXTRA_AUS.index(a) for a in C.ALL_AUS]


def all_aus(labels8, extra4):
    """(B, 12) theo thứ tự C.ALL_AUS từ nhãn 8 AU (thứ tự AU_NAMES) và 4 AU thêm (thứ tự C.EXTRA_AUS)."""
    return torch.cat([labels8, extra4], dim=1)[:, _COLUMNS].float()


def v2_targets(labels8, extra4):
    """Trả (nhãn mềm (B, 7), mask (B,)): mask = 0 ở frame mơ hồ (không tính L_we)."""
    y = (all_aus(labels8, extra4) > 0.5).float()
    p, s = P_MATRIX.to(y.device), S_MATRIX.to(y.device)
    cover = y @ p
    score = cover + SECONDARY_WEIGHT * (y @ s)
    none = y.sum(1) == 0
    keep = none | (cover.max(1).values >= MIN_COVER - TOL)
    best = (score >= score.max(1, keepdim=True).values - TOL).float()
    soft = best / best.sum(1, keepdim=True)
    targets = torch.cat([soft, torch.zeros_like(soft[:, :1])], dim=1)
    targets[none] = 0.
    targets[none, C.NEUTRAL] = 1.
    targets[~keep] = 0.
    return targets, keep.float()


def v1_targets(labels8, matrix):
    """Đúng quy tắc V1 (train_contrastive): one-hot argmax(Y_a · M_AE), không AU → Neutral; không loại frame nào."""
    k = (labels8 @ matrix).argmax(1)
    k[labels8.sum(1) == 0] = C.NEUTRAL
    return torch.nn.functional.one_hot(k, len(C.EXPR_NAMES)).float(), torch.ones(len(labels8), device=labels8.device)


def masked_expr_bce(pe, targets, mask, eps=1e-8):
    """BCE của V1 (`ExpressionBCELoss`) trên nhãn mềm, trung bình trên frame không bị loại.
    Mask toàn 1 cho đúng giá trị ExpressionBCELoss của V1."""
    per = targets * torch.log(pe.clamp(min=eps)) + (1 - targets) * torch.log((1 - pe).clamp(min=eps))
    per = per.mean(dim=-1)
    return -(per * mask).sum() / mask.sum().clamp(min=1.)
