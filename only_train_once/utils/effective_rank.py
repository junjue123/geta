# -*- coding: utf-8 -*-
"""I5: 权重的有效秩(r_eff)。**只读诊断**, 不参与训练、不改任何决策。

两种口径一起给, 避免单个定义在论文里被质疑:

- `participation`(参与率): r = (Σσ)² / Σσ² = 1 / Σp², 对谱的"铺开程度"最敏感,
  压缩如果只压掉了零空间, 它几乎不变; 一旦把功能方向也压掉, 它立刻掉。
- `r@p_star`(能量秩): 取最小的 k 使前 k 个奇异值的能量占比 >= p_star,
  直接对应"要保留多少维才保住 p_star 的信息", 论文里更好解释。

对所有 2D 权重(把 conv 的 [Cout, Cin, k, k] reshape 成 [Cout, Cin*k*k])逐层算,
再按层参数量加权平均, 得全模型一个数。
"""

import torch


@torch.no_grad()
def _layer_stats(w, p_star):
    m = w.detach().float()
    if m.dim() > 2:
        m = m.reshape(m.shape[0], -1)
    elif m.dim() == 1:
        return None
    if min(m.shape) < 2:
        return None
    s = torch.linalg.svdvals(m)
    e = s.to(torch.float64).square()
    total = float(e.sum())
    if total <= 0.0:
        return None
    p = e / total
    participation = 1.0 / float(p.square().sum())
    cum = torch.cumsum(p, 0)
    _thr = torch.tensor(float(p_star), dtype=torch.float64, device=p.device)
    k = int(torch.searchsorted(cum, _thr) + 1)
    return participation, min(k, int(p.numel())), int(m.shape[0] * m.shape[1])


@torch.no_grad()
def model_effective_rank(model, p_star=0.9, skip_names=("d_quant", "t_quant", "q_m")):
    """返回 (participation, rank_at_pstar, n_layers)。按层参数量加权平均。"""
    acc_p, acc_r, acc_w = 0.0, 0.0, 0.0
    n = 0
    for name, param in model.named_parameters():
        if any(k in name for k in skip_names):
            continue
        st = _layer_stats(param, p_star)
        if st is None:
            continue
        pr, r, size = st
        acc_p += pr * size
        acc_r += r * size
        acc_w += size
        n += 1
    if acc_w <= 0:
        return 0.0, 0.0, 0
    return acc_p / acc_w, acc_r / acc_w, n


def note_peak(state, pr, epoch, bi, warn_drop=0.3):
    """维护"峰值 + 跌幅告警"状态, 纯函数(不改训练)。

    state 需含 peak / warn_ep 两个键(首次可缺)。返回 dict:
      {"peak": 峰值, "ratio": 相对峰值的跌幅, "warn": 本次是否该告警}
    warn 语义: 跌幅 >= warn_drop 且本期还没报过 -> 报一次(每期最多一次)。
    """
    peak = state.get("peak")
    if peak is None or pr > peak:
        state["peak"] = pr
        return {"peak": pr, "ratio": 0.0, "warn": False}
    ratio = 0.0 if peak <= 0 else 1.0 - float(pr) / float(peak)
    warn = (ratio >= float(warn_drop)) and (state.get("warn_ep") != epoch)
    if warn:
        state["warn_ep"] = epoch
    return {"peak": peak, "ratio": ratio, "warn": bool(warn)}
