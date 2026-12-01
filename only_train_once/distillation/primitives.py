"""第3章蒸馏的纯函数原语: 组内统计、logits 取用、BN 临时切换。

从 runtime.py 抽出, 目的是让 decision / feature 两层的 term 模块直接复用同一套
数值口径, 而不需要回指 runtime(否则 terms -> runtime -> terms 循环 import)。
"""
import torch


def _group_zscore(x):
    """组内(dim=1, G 个视图)做 z-score。组内无差异时返回全 0(该路本来就没有组内信号)。"""
    mu = x.mean(dim=1, keepdim=True)
    sd = x.std(dim=1, keepdim=True, unbiased=False)
    return (x - mu) / (sd + 1e-6)


def _hybrid_adv(R, r_ref):
    """退化组的救急参考点: 组内有差异 -> 组内中心化(信号无偏); 组内完全一致 -> 固定参考点。"""
    mean = R.mean(dim=1, keepdim=True)
    std = R.std(dim=1, keepdim=True, unbiased=False)
    return torch.where((std > 1e-6).expand_as(R), R - mean, R - r_ref)


def _ranked_reward(score):
    """组内名次 -> reward = rank/(G-1) ∈ [0,1]; 并列取平均名次。
    全并列时每项都是 0.5(该组确实没有区分度, 不给假信号)。"""
    G = score.size(1)
    if G < 2:
        return torch.zeros_like(score)
    less = (score.unsqueeze(2) > score.unsqueeze(1)).float().sum(2)
    equal = (score.unsqueeze(2) == score.unsqueeze(1)).float().sum(2)
    return (less + 0.5 * (equal - 1.0)) / float(G - 1)


def _logits(out):
    return out[0] if isinstance(out, tuple) else out


class _bn_eval:
    """把 BN 临时切到 eval。

    视图与取特征的前向会各走一遍, 若保持 train 模式, 每步 BN 的 running stats
    会被更新 G+2 次而不是 1 次 —— 等于把 BN 的动量放大一个数量级, 且被合成视图
    污染。这里只冻结"额外前向", 主前向仍按 train 走。
    """

    def __init__(self, model, mode="eval"):
        self.model = model
        self.mode = str(mode)
        self.mods = []
        self._trs = {}

    def __enter__(self):
        # mode='eval'  —— 历史口径: 用 running stats(总体统计量)。
        # mode='batch' —— 15:36 新增: 保留 train 模式但临时 track_running_stats=False,
        #   让视图前向用**批内统计量**(与训练主前向同口径), 且不污染 running stats 的动量。
        #   起因: 训练主前向用批统计量时 clean acc 0.90, 而 eval 口径算出的 reward
        #   看到 all_wrong=0.85 —— 两者差 8 倍, 蒸馏等于在优化一个失效前向。
        _want_batch = (self.mode == "batch")
        for m in self.model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)) and m.training:
                if _want_batch:
                    self._trs[m] = m.track_running_stats
                    m.track_running_stats = False
                else:
                    m.eval()
                self.mods.append(m)
        return self

    def __exit__(self, *a):
        for m in self.mods:
            if m in self._trs:
                m.track_running_stats = self._trs[m]
            else:
                m.train()
        self.mods = []
        self._trs = {}
