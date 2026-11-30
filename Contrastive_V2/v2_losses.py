"""SA-Con (đề cương §9.4) và IAT (§9.5), khoá 30/11/2026.

Ký hiệu: s_i subject của frame i, J Jaccard tập 8 AU, z embedding chiếu 128 chiều đã chuẩn hoá L2, τ = 0.1, h = 1.
- `GlobalSALoss`: positive w_ij = J(y_i, y_j)·1[s_i ≠ s_j]; anchor chỉ là frame có ít nhất một AU; mẫu số có trọng số
  1 + h cho negative cùng subject có J < 0.5.
- `NodeSALoss`: mỗi AU c có queue "bật" và queue "tắt" (key của momentum encoder, kèm subject). Anchor: mẫu có c bật.
  Positive: key bật của subject khác. Negative: key tắt, cùng subject thì trọng số 1 + h. Key bật cùng subject không
  tham gia. Trung bình đều trên các AU có anchor hợp lệ.
- `c5_alpha`: hệ số của phần contrastive, đo trên fit trước khi train, rồi trả mô hình về đúng trạng thái cũ.
- `SubjectHead`: head subject tuyến tính sau lớp đảo gradient (IAT), λ = 0.5.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def jaccard(ya, yb):
    """(Na, C), (Nb, C) nhị phân → (Na, Nb). Hai tập rỗng → 0 (V2 không có positive trung tính)."""
    ya, yb = (ya > 0.5).float(), (yb > 0.5).float()
    inter = ya @ yb.t()
    union = ya.sum(1, keepdim=True) + yb.sum(1).unsqueeze(0) - inter
    return torch.where(union > 0, inter / union.clamp(min=1e-8), torch.zeros_like(inter))


class GlobalSALoss(nn.Module):
    def __init__(self, temperature=0.1, hard_weight=1.0):
        super().__init__()
        if temperature <= 0 or hard_weight < 0:
            raise ValueError("temperature > 0 and hard_weight >= 0 required")
        self.temperature, self.hard_weight = float(temperature), float(hard_weight)

    def forward(self, z, y, s):
        b = z.size(0)
        eye = torch.eye(b, dtype=torch.bool, device=z.device)
        j = jaccard(y, y)
        same = s.view(-1, 1) == s.view(1, -1)
        w = (j * (~same).float()).masked_fill(eye, 0.)
        anchors = (y > 0.5).any(1) & (w.sum(1) > 1e-8)
        if not anchors.any():
            return z.sum() * 0.
        omega = 1. + self.hard_weight * (same & (j < 0.5) & ~eye).float()
        logits = (z @ z.t() / self.temperature).masked_fill(eye, float("-inf"))
        log_den = torch.logsumexp(logits + torch.log(omega), dim=1, keepdim=True)
        log_prob = (logits - log_den).masked_fill(eye, 0.)
        per = -(w * log_prob).sum(1) / w.sum(1).clamp(min=1e-8)
        return per[anchors].mean()


class PerAUQueues(nn.Module):
    """Mỗi AU một vòng "bật" và một vòng "tắt" lưu key + subject. Ghi bằng cắt lát (tất định trên GPU)."""

    def __init__(self, num_aus=8, dim=128, on_size=1024, off_size=4096):
        super().__init__()
        self.num_aus, self.sizes = num_aus, {"on": int(on_size), "off": int(off_size)}
        for kind, size in self.sizes.items():
            self.register_buffer(f"{kind}_feats", torch.zeros(num_aus, size, dim))
            self.register_buffer(f"{kind}_subj", torch.full((num_aus, size), -1, dtype=torch.long))
            self.register_buffer(f"{kind}_ptr", torch.zeros(num_aus, dtype=torch.long))
            self.register_buffer(f"{kind}_fill", torch.zeros(num_aus, dtype=torch.long))

    @torch.no_grad()
    def _push(self, kind, c, feats, subj):
        size = self.sizes[kind]
        feats, subj = feats[-size:], subj[-size:]
        n = feats.size(0)
        if n == 0:
            return
        buf_f, buf_s = getattr(self, f"{kind}_feats"), getattr(self, f"{kind}_subj")
        ptr = int(getattr(self, f"{kind}_ptr")[c])
        first = min(n, size - ptr)
        buf_f[c, ptr:ptr + first] = feats[:first]
        buf_s[c, ptr:ptr + first] = subj[:first]
        if n > first:
            buf_f[c, :n - first] = feats[first:]
            buf_s[c, :n - first] = subj[first:]
        getattr(self, f"{kind}_ptr")[c] = (ptr + n) % size
        fill = getattr(self, f"{kind}_fill")
        fill[c] = min(int(fill[c]) + n, size)

    @torch.no_grad()
    def enqueue(self, keys, labels, subj):
        keys, on = keys.detach(), labels > 0.5
        for c in range(self.num_aus):
            self._push("on", c, keys[on[:, c], c], subj[on[:, c]])
            self._push("off", c, keys[~on[:, c], c], subj[~on[:, c]])

    def get(self, kind, c):
        n = int(getattr(self, f"{kind}_fill")[c])
        return getattr(self, f"{kind}_feats")[c, :n], getattr(self, f"{kind}_subj")[c, :n]


class NodeSALoss(nn.Module):
    def __init__(self, temperature=0.1, hard_weight=1.0):
        super().__init__()
        if temperature <= 0 or hard_weight < 0:
            raise ValueError("temperature > 0 and hard_weight >= 0 required")
        self.temperature, self.hard_weight = float(temperature), float(hard_weight)
        self.last_eligible = None

    def forward(self, za, ka, y, s, queues=None):
        """za: (B, A, D) của mô hình đang train; ka: (B, A, D) key của momentum encoder cho cùng batch (không gradient)."""
        b, a, _ = za.shape
        on = y > 0.5
        losses, eligible = [], torch.zeros(a, device=za.device)
        for c in range(a):
            anchors = on[:, c]
            if not anchors.any():
                continue
            q, sa = za[anchors, c], s[anchors]
            on_k, on_s = ka[on[:, c], c].detach(), s[on[:, c]]
            off_k, off_s = ka[~on[:, c], c].detach(), s[~on[:, c]]
            if queues is not None:
                qf, qs = queues.get("on", c)
                on_k, on_s = torch.cat([on_k, qf]), torch.cat([on_s, qs])
                qf, qs = queues.get("off", c)
                off_k, off_s = torch.cat([off_k, qf]), torch.cat([off_s, qs])
            if off_k.size(0) == 0:
                continue
            positive = sa.view(-1, 1) != on_s.view(1, -1)
            valid = positive.any(1)
            if not valid.any():
                continue
            lp = q @ on_k.t() / self.temperature
            ln = q @ off_k.t() / self.temperature
            neg_w = 1. + self.hard_weight * (sa.view(-1, 1) == off_s.view(1, -1)).float()
            den = torch.logsumexp(torch.cat([lp.masked_fill(~positive, float("-inf")), ln + torch.log(neg_w)], 1),
                                  dim=1, keepdim=True)
            per = -((lp - den).masked_fill(~positive, 0.)).sum(1) / positive.sum(1).clamp(min=1)
            losses.append(per[valid].mean())
            eligible[c] = 1.
        self.last_eligible = eligible.detach()
        return torch.stack(losses).mean() if losses else za.sum() * 0.


class MomentumKeyEncoder:
    """Bản sao mô hình cập nhật kiểu MoCo (m = 0.999). Tạo bằng deepcopy, không rút số ngẫu nhiên nào."""

    def __init__(self, model, momentum=0.999):
        self.module = copy.deepcopy(model)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.momentum = float(momentum)

    @torch.no_grad()
    def update(self, model):
        for pk, pq in zip(self.module.parameters(), model.parameters()):
            pk.mul_(self.momentum).add_(pq.detach(), alpha=1 - self.momentum)

    @torch.no_grad()
    def keys(self, images):
        self.module.train()
        return self.module(images, return_proj=True)[5]


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class SubjectHead(nn.Module):
    """IAT: đoán subject từ V_a.mean(1); gradient về backbone bị đảo dấu và nhân λ."""

    def __init__(self, in_dim, n_subjects, lam=0.5):
        super().__init__()
        self.fc, self.lam = nn.Linear(in_dim, n_subjects), float(lam)

    def forward(self, feat):
        return self.fc(_GradReverse.apply(feat, self.lam))


def _grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = [g.pow(2).sum() for g in grads if g is not None]
    return torch.sqrt(torch.stack(sq).sum()) if sq else torch.zeros((), device=loss.device)


def c5_alpha(model, key_encoder, batches, wa_loss, global_loss, node_loss, device, n_batches=200, ratio=0.5):
    """Quy tắc C5: α = ratio · trung vị(‖∇L_wa‖ / ‖∇(L_global-SA + L_node-SA)‖) trên khối cuối của backbone,
    đo trên `n_batches` batch fit, không cập nhật trọng số. Trạng thái mô hình (kể cả BN), momentum encoder và
    RNG được trả về y như trước, nên run `sacon` vẫn ghép cặp với `base2`. `batches` phải dùng bộ sinh số riêng."""
    params = [p for p in model.backbone.layer4.parameters() if p.requires_grad]
    state, kstate = copy.deepcopy(model.state_dict()), copy.deepcopy(key_encoder.module.state_dict())
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    ratios = []
    try:
        model.train()
        for step, (images, labels, _, subj) in enumerate(batches):
            if step >= n_batches:
                break
            images, labels, subj = images.to(device), labels.to(device), subj.to(device)
            out = model(images, return_proj=True)
            lwa = wa_loss(out[2], labels)
            keys = key_encoder.keys(images)
            lcon = global_loss(out[4], labels, subj) + node_loss(out[5], keys, labels, subj, None)
            n_wa, n_con = _grad_norm(lwa, params), _grad_norm(lcon, params)
            if float(n_con) > 0:
                ratios.append(float(n_wa) / float(n_con))
            model.zero_grad(set_to_none=True)
    finally:
        model.load_state_dict(state)
        key_encoder.module.load_state_dict(kstate)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        model.train(was_training)
    if not ratios:
        raise RuntimeError("C5: không batch nào có gradient contrastive")
    ordered = sorted(ratios)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return float(ratio * median), len(ratios)
