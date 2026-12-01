# -*- coding: utf-8 -*-
"""特征蒸馏 term 接口（迁移序第 3 步）。

一个 term = 一种"逐 tap 把学生特征拉向教师特征"的算法。编排器（DistillRuntime
的 _feature_loss_chan_kl / _feature_loss_v2）负责取 tap、取教师、多教师加权、
tap_norm、全局重标定、scale_guard；term 只负责"给定一对 (fs, ft) 算出这一项"。

新增一种特征蒸馏 = 写一个 FeatureTerm 子类并在 FEATURE_TERMS 注册一行，
不需要再动 _feature_loss_v2 里的 if/elif。

接口契约：
  name            配置里 feature.mode 的取值
  multi_teacher   True -> 走 _feature_loss_v2（多教师加权 + ce_ref 重标定）；
                  False -> 走 _feature_loss_chan_kl（单教师、alpha/tap_weight 自带）
  cfg_key         该 term 在 feature 块下的子配置键（attention/mgd/rkd）
  tap_loss(fs, ft, cfg, ctx) -> (loss_or_None, stats)
                  stats 是"该 tap 的量", 由编排器统一加前缀(chan_kl 用 feat_<name>)。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Unset:
    def __repr__(self):
        return "<unset>"


UNSET = _Unset()


class TapContext:
    """term 需要的运行时上下文。role 惰性求值，attention/rkd 不会碰 _mgd_role。"""

    __slots__ = ("rt", "name", "ep", "key_suffix", "kept", "_role")

    def __init__(self, rt, name, ep=None, key_suffix="", kept=None, role=UNSET):
        self.rt = rt
        self.name = name
        self.ep = ep
        self.key_suffix = key_suffix
        self.kept = kept if kept is not None else []
        self._role = role

    @property
    def role(self):
        if self._role is UNSET:
            self._role = self.rt._mgd_role(self.ep)
        return self._role


class FeatureTerm:
    """特征蒸馏 term 基类。"""

    name = "base"
    multi_teacher = True
    cfg_key = ""

    def tap_loss(self, fs, ft, cfg, ctx):
        raise NotImplementedError


class ChanKLTerm(FeatureTerm):
    """逐通道分布 KL（历史默认）。alpha*weight 在 term 内部，量级由调用方按 ce_ref 不用重标定。"""

    name = "chan_kl"
    multi_teacher = False
    cfg_key = ""

    def tap_loss(self, fs, ft, cfg, ctx):
        rt, n = ctx.rt, ctx.name
        ps = rt._chan_dist(fs)
        # P0: 去重 tap。resnet20 是 layer3 -> avg_pool2d(8,8) -> linear, 而
        # _chan_dist 对 4D 特征按空间均值降到逐通道分布, 于是
        # avg_pool 的 tap 恰好等于 layer3 的空间均值(实测两者 KL 完全相同
        # 0.1020/0.1020、0.0960/0.0960), 等于 layer3 被 alpha 计了两次。
        dup = None
        for m, ps_m in ctx.kept:
            if ps.shape == ps_m.shape and torch.allclose(
                    ps.detach(), ps_m.detach(), atol=1e-6, rtol=1e-4):
                dup = m
                break
        if dup is not None:
            rt._warn_once(f"dup_{n}",
                          f"tap '{n}' 与 '{dup}' 的逐通道分布完全相同, 已去重"
                          f"(否则同一个量被 alpha 计两次); 建议从 feature.taps 删掉一个")
            return None, {}
        ctx.kept.append((n, ps))
        with torch.no_grad():
            pt = rt._chan_dist(ft)
        if cfg["divergence"] == "forward":
            kl = F.kl_div(torch.log(ps + 1e-8), pt, reduction="batchmean")
        else:
            kl = F.kl_div(torch.log(pt + 1e-8), ps, reduction="batchmean")
        w = rt._tap_weight(n, cfg["budget"])
        term = cfg["alpha"] * w * kl
        return term, {n: float(kl.detach())}


class AttentionTerm(FeatureTerm):
    """空间 attention：通道维聚合 -> 每样本归一化 -> MSE。"""

    name = "attention"
    multi_teacher = True
    cfg_key = "attention"

    def tap_loss(self, fs, ft, cfg, ctx):
        a = cfg["attention"] if "attention" in cfg else cfg
        p = float(a.get("p", 2.0))
        norm = str(a.get("norm", "l2"))
        loss_type = str(a.get("loss", "mse"))

        def _map(x):
            m = x.abs().pow(p).sum(dim=1, keepdim=True)   # [B,1,H,W]
            if m.shape[-2:] != fs.shape[-2:]:
                m = F.interpolate(m, size=fs.shape[-2:], mode="bilinear",
                                  align_corners=False)
            if norm == "mean":
                m = m / (m.mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
            else:
                m = m / (m.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)
            return m

        ms = _map(fs)
        with torch.no_grad():
            mt = _map(ft)
            if mt.shape[-2:] != ms.shape[-2:]:
                mt = F.interpolate(mt, size=ms.shape[-2:], mode="bilinear",
                                   align_corners=False)
        if loss_type == "smooth_l1":
            return F.smooth_l1_loss(ms, mt), {}
        return F.mse_loss(ms, mt), {}


class MGDTerm(FeatureTerm):
    """MGD：遮住学生特征，用训练期 generator 重建教师完整特征。"""

    name = "mgd"
    multi_teacher = True
    cfg_key = "mgd"

    def tap_loss(self, fs, ft, cfg, ctx):
        rt = ctx.rt
        name = ctx.name
        c = int(fs.shape[1])
        tc = int(ft.shape[1])
        if fs.shape[-2:] != ft.shape[-2:]:
            ft = F.interpolate(ft, size=fs.shape[-2:], mode="bilinear",
                               align_corners=False)
        persist = str(cfg.get("persist", "epoch"))
        loss_type = str(cfg.get("loss", "mse"))
        # persist=epoch(历史行为): generator 绑教师 epoch, nearest/random 每期一换
        #   就等于每期新建一套随机初始化的 generator -> 每期开头 raw loss 甩 3~5 倍。
        # persist=role: 绑教师角色, 角色不变则 generator 跨期延续, 冲击消失, 且
        #   _mgd_gens 不再随 epoch 无限增长(旧实现在 60 期里攒到 3*60*taps 个)。
        suffix = str(ctx.key_suffix) if persist == "epoch" else str(ctx.role or ctx.key_suffix)
        key = (name, c, tc, fs.shape[-2], fs.shape[-1], fs.device, suffix)
        gen = rt._mgd_gens.get(key)
        if gen is None:
            layers = [
                nn.Conv2d(c, c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1),
            ]
            if tc != c:
                # 结构化剪枝后 teacher/student 通道数不同: 末尾加 1x1 适配,
                # 否则 MSE 的两个张量通道数对不上。
                layers.append(nn.Conv2d(c, tc, 1))
            gen = nn.Sequential(*layers).to(fs.device)
            rt._mgd_gens[key] = gen
            rt._mgd_opts[key] = torch.optim.Adam(gen.parameters(), lr=float(cfg["lr"]))
            rt.log("DISTILL", f"MGD generator 初始化: {name} C={c}->{tc} "
                               f"HxW={tuple(fs.shape[-2:])} key={suffix} "
                               f"loss={loss_type} persist={persist}")
        if not hasattr(rt, "_mgd_dom_warn"):
            rt._mgd_dom_warn = set()
        ratio = float(cfg["mask_ratio"])
        # domain=alive: 只在"存活通道域"内采样遮挡并计算损失。被剪死的通道在学生侧
        # 恒为 0, 教师侧因 BN 仿射并不为 0, 全图 mse 因此持续惩罚剪枝本身(见
        # _mgd_mse docstring); partial 想免罚但 clamp(t-s,0) 对死通道恒正, 落空。
        # alive 由 tap 对应 conv2 的权重范数反推, 教师特征同域置零, 分母取存活元素数。
        # full=历史口径, 行为不变。
        _dom = str(cfg.get("domain", "full") or "full").lower()
        alive = None
        if _dom == "alive":
            alive = rt._tap_alive_mask(name, c, fs)
            if alive is None and (name, suffix) not in rt._mgd_dom_warn:
                rt._mgd_dom_warn.add((name, suffix))
                rt.log("DISTILL", f"domain=alive 但 {name} 取不到存活掩码, 退回 full")
        mask_mode = str(cfg.get("mask_mode", "random") or "random").lower()
        if mask_mode == "pruned":
            # F8: 把"被剪掉的通道"整组置零, 不足部分随机补足到 ratio。
            # 剪枝通道的 conv 权重恒为 0(commit 后置零, 量化不改变 0), 所以不用把
            # DACO 的 group mask 跨模块传进来 —— 直接从 tap 对应 conv2 的权重反推。
            alive = rt._tap_alive_mask(name, c, fs)
            if alive is not None:
                dead_frac = 1.0 - float(alive.mean())
                extra = ratio - dead_frac
                if extra > 0:
                    keep_p = 1.0 - extra / max(float(alive.mean()), 1e-6)
                    rnd = (torch.rand_like(fs) < keep_p).float()
                    mask = alive * rnd
                else:
                    mask = alive
            else:
                mask = (torch.rand_like(fs) >= ratio).float()
        else:
            if alive is not None:
                # 存活域内的逐元素遮挡: 死通道整列不参与, 存活元素按 ratio 遮挡
                mask = alive * (torch.rand_like(fs) >= ratio).float()
            else:
                mask = (torch.rand_like(fs) >= ratio).float()
        # domain=alive: 教师侧同域置零, 死通道不再是重建目标; 分母取存活元素数。
        # dead_weight>0(软权重): 死通道不整列排除, 只给 dead_weight 的监督权重且教师目标
        # 保持原值(不置零), 用来把"排除死通道"这个想法本身与"硬排除"这个操作分开。
        _dw = float(cfg.get("dead_weight", 0.0) or 0.0)
        if alive is not None and tc == c:
            if _dw > 0:
                _w = alive + _dw * (1.0 - alive)
                ft_d = ft
            else:
                _w = alive
                ft_d = ft * alive
        else:
            _w = None
            ft_d = ft
        # 分母必须带 batch 维: 分子是 ((rec-ft_d)**2 * alive).sum() (对 B*C*H*W 求和),
        # 只除 alive*H*W 会恰好把该项放大 B 倍(B=128 时 feat_layer2 0.2732->34.9701,
        # 与 full 逐位吻合, feat_scale 0.0625->0.0005)。梯度上 scale=tr*ce/raw 能把 B
        # 抵消, 但 raw/per-tap 读数与 scale_guard、tap_norm 的阈值都按 full 的全维均值口径
        # 标定, 跨 tap 的 EMA 与 ref_floor 会因此失配, 故按 B*alive*H*W 归一。
        _den = (float(fs.shape[0]) * float(_w.sum())
                * float(fs.shape[-2] * fs.shape[-1])
                if _w is not None else 0.0)
        alive_t = _w if _den > 0 else None
        # 先只更新 generator（学生特征 detach），再把 generator 放回学生图里，
        # 避免同一次 backward 同时累计学生和 generator 的梯度。
        s_det = fs.detach() * mask
        rec_det = gen(s_det)
        # generator 恒用原始 MSE: 它要学的是"重建教师", 与方向无关。若这里也用 partial,
        # 一旦随机初始化让重建值整体高于教师, g_loss 恒为 0 -> 生成器不更新 -> 重建值
        # 继续高于教师 -> 学生项也恒 0。实测(F9 首跑 ep1 step0/100/200/300):
        # feat_layer2=feat_layer3=0.0000, feat_scale 撞 1000 上限, 特征项整段空转。
        # 所以 partial 只作用在学生项。
        g_loss = ((((rec_det - ft_d) ** 2) * alive_t).sum() / max(_den, 1.0)
                  if _den > 0 else F.mse_loss(rec_det, ft))
        opt = rt._mgd_opts[key]
        opt.zero_grad(set_to_none=True)
        g_loss.backward()
        opt.step()
        rec = gen(fs * mask)
        if _den > 0 and (name, suffix) not in getattr(rt, "_mgd_dom_dbg", set()):
            if not hasattr(rt, "_mgd_dom_dbg"):
                rt._mgd_dom_dbg = set()
            rt._mgd_dom_dbg.add((name, suffix))
            _num = float((((rec - ft_d) ** 2) * alive_t).sum())
            rt.log("DISTILL",
                   f"domain=alive {name} alive_ratio={float(alive.mean()):.3f} "
                   f"den={_den:.1f} num={_num:.3f} "
                   f"out={_num / max(_den, 1.0):.5f} "
                   f"fs_absmean={float(fs.abs().mean()):.4f} "
                   f"ft_absmean={float(ft.abs().mean()):.4f}")
        if _den > 0 and loss_type == "mse":
            out = (((rec - ft_d) ** 2) * alive_t).sum() / max(_den, 1.0)
        else:
            out = rt._mgd_mse(rec, ft_d, loss_type)
        # 相对化(opt-in, mgd.norm=energy): 裸 MSE 的量级随压缩进程漂 3~4 个数量级,
        # 全局重标定只能把"占比"钉在 target, 乘数会被压到 1e-4 级 -> 该项事实空转
        # (ema 臂 ep2-11: feat_layer3 raw 0.14->5410, feat_scale 0.15->0.0000, val 低 1.5~2pt)。
        # 除以教师能量后量级恒 O(1), 与 s2h 侧已有做法(term = mse / soft.pow(2).mean())对齐。
        _nm = str(cfg.get("norm", "none") or "none").lower()
        if _nm == "energy":
            _den = float(ft.pow(2).mean().detach())
            out = out / (torch.as_tensor(_den, device=out.device) + 1e-6)
        # sat_clip(默认 0=关): 相对化后距离饱和(两特征近正交, term->1)时梯度恒定,
        # 会把量化权重反复推过 8bit 栅格(s2h ep5: term 0.99 恒定 -> w_rel max 10.3,
        # val 0.8486->0.5685)。clamp 到上限后超界处梯度为 0, 等于不再施加推力。
        _sc = float(cfg.get("sat_clip", 0.0) or 0.0)
        if _sc > 0:
            out = torch.clamp(out, max=_sc)
        if loss_type == "partial":
            # 空转护栏: 学生项恒 0 时这条臂等于没有特征蒸馏, 不能按"有效"记。
            zk = (name, suffix)
            if float(out.detach()) < 1e-6:
                cnt = rt._mgd_zero.get(zk, 0) + 1
                rt._mgd_zero[zk] = cnt
                if cnt == 50:
                    rt.log("DISTILL",
                           f"MGD partial 在学生项连续 50 步为 0 ({name}): "
                           "重建值整体高于教师, 特征项空转, 本臂不能按'有效'记")
            else:
                rt._mgd_zero[zk] = 0
        return out, {}


class RKDTerm(FeatureTerm):
    """RKD：只匹配样本间距离/角度，天然不要求通道数一致。"""

    name = "rkd"
    multi_teacher = True
    cfg_key = "rkd"

    def tap_loss(self, fs, ft, cfg, ctx):
        rt = ctx.rt
        b = fs.shape[0]
        if b < 2:
            rt._warn_once("rkd_b1", "RKD 需要 batch>=2，当前跳过")
            return None, {}
        vs = fs.flatten(1)
        vt = ft.flatten(1)
        vs = F.normalize(vs, dim=1)
        vt = F.normalize(vt, dim=1)
        if cfg.get("distance") == "angle":
            ss = vs @ vs.t()
            tt = vt @ vt.t()
            return F.smooth_l1_loss(ss, tt.detach()), {}
        ds = torch.cdist(vs, vs)
        dt = torch.cdist(vt, vt)
        # 用 batch 内平均距离归一化，消除教师/学生特征尺度差。
        ds = ds / (ds.mean() + 1e-8)
        dt = dt / (dt.mean() + 1e-8)
        return F.smooth_l1_loss(ds, dt.detach()), {}


FEATURE_TERMS = {t.name: t for t in (ChanKLTerm(), AttentionTerm(), MGDTerm(), RKDTerm())}


def get_feature_term(mode):
    """按 feature.mode 取 term 实例；未知取值直接失败（与历史 RuntimeError 同文案）。"""
    if isinstance(mode, FeatureTerm):
        return mode
    try:
        return FEATURE_TERMS[str(mode)]
    except KeyError:
        raise RuntimeError(f"未知 feature.mode={mode!r}")


def list_feature_terms():
    return sorted(FEATURE_TERMS)


# =============================================================================
# 权重层 term: weight.mode 的"球惩罚"实现
# =============================================================================
class WeightTerm:
    """权重正则 term 基类。hard 模式不是 term —— 它是 opt.step() 之后的事后投影,
    留在 optimizer 侧; 这里只收"加进 loss 的惩罚项"。
    """

    name = "base"

    def penalty(self, rt, cfg):
        """返回 (pen_or_None, stats)。stats 的键就是日志里的名字。"""
        raise NotImplementedError


class SoftBallTerm(WeightTerm):
    """W3 软球: 越界量用平方惩罚回拉(而不是每步事后硬投影)。"""

    name = "soft"

    def penalty(self, rt, cfg):
        if not rt.anchor:
            return None, {}
        _eps = float(cfg["epsilon0"])
        _beta = float(cfg.get("soft_beta", 0.05))
        _an = rt._anchor_norm_t
        # 相对越界量对小范数张量没有意义(||a||~1e-4 时 limit=5e-6, 一点漂移
        # 就让比值上千, 平方后直接把 loss 打成 NaN)。所以只约束 ||a||>1e-3 的张量,
        # 并把比值 clamp 到 [0,3], 再**取均值**而不是求和 —— 与张量个数、范数量级解耦。
        _valid = _an > 1e-3
        _dn = torch.stack(torch._foreach_norm([p - a for p, a in rt._pairs], 2.0))
        # 与硬投影同一条判据: 结构被剪枝改过(nnz 变了)的张量不算"漂移",
        # 惩罚它等于把剪枝撤销(joint 段每步会误伤 ~43 个张量)。
        _nnz = torch.stack([torch.count_nonzero(p).double() for p, _ in rt._pairs])
        _valid = _valid & (_nnz == rt._anchor_nnz_t)
        _limit = (_eps * _an).clamp(min=1e-12)
        _rel = (_dn / _limit - 1.0).clamp(min=0.0, max=3.0)
        _rel = torch.where(_valid, _rel, torch.zeros_like(_rel))
        _denom = _valid.sum().clamp(min=1).to(_rel.dtype)
        pen = _beta * (_rel * _rel).sum() / _denom
        _ratio = torch.where(_valid, _dn / _an.clamp(min=1e-12), torch.zeros_like(_dn))
        st = {"w_soft": float(pen.detach())}
        st["w_rel_p90"] = float(torch.quantile(_ratio, 0.9)) if _ratio.numel() >= 2 else 0.0
        return pen, st


class QuantGridTerm(WeightTerm):
    """W4 量化球: 罚"潜在权重离 8bit 量化格点有多远"。"""

    name = "quant"

    def penalty(self, rt, cfg):
        if not rt._pairs:
            return None, {}
        _bits = int(cfg.get("quant_bits", 8) or 8)
        if _bits < 2:
            raise ValueError("quant_bits 应 >= 2; 1-bit 不能沿用 qmax=2^(bits-1)-1 的格点")
        _beta = float(cfg.get("quant_beta", 0.5))
        _delta = float(cfg.get("quant_delta", 0.0) or 0.0)
        _qmax = float(2 ** (_bits - 1) - 1)
        _terms, _rels = [], []
        _means = []
        for p, _a in rt._pairs:
            _scale = p.detach().abs().max() / _qmax
            if float(_scale) < 1e-12:
                continue
            _q = (torch.round(p / _scale) * _scale).detach()
            # 残差用"格距"为单位: |w-Q(w)|/scale ∈ [0, 0.5], 与权重绝对量级无关。
            # 用绝对残差的话 (权重 ~1e-2, 残差 ~1e-3) 平方后 ~1e-6, 惩罚恒为 0
            # —— 实测 step0 就打出 w_quant=0.0000, 等于又一个空转平台。
            _res = ((p - _q).abs() / _scale)
            _rels.append(float(_res.detach().max()))
            # max 恒为 ~0.5(26 万个元素里总有一个落在格点中间), 平均值才说明
            # "整体离格点有多远"; 机制若真在拉, 这个均值该逐期下降。
            _means.append(_res.detach().mean())
            if _delta > 0.0:
                _res = (_res - _delta).clamp(min=0.0)
            # 逐张量取均值再跨张量平均: 惩罚量级与张量个数/元素数解耦,
            # 梯度也不至于被 267k 元素摊薄成 0。
            _terms.append(_res.pow(2).mean())
        if not _terms:
            return None, {}
        pen4 = _beta * torch.stack(_terms).mean()
        st = {"w_quant": float(pen4.detach())}
        st["w_qres_max_q"] = max(_rels)   # 0.5=刚好落在两格点中间, 越小越贴格点
        st["w_qres_mean_q"] = float(torch.stack(_means).mean())
        return pen4, st


WEIGHT_TERMS = {t.name: t for t in (SoftBallTerm(), QuantGridTerm())}


def get_weight_term(mode):
    """soft/quant 取 term；hard 或未知取值返回 None（历史行为：不加惩罚、由投影负责）。"""
    return WEIGHT_TERMS.get(str(mode))
