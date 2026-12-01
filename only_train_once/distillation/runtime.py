"""第3章: 蒸馏运行时——把开关组翻译成真正的损失与约束。

三层介入, 各自只在"该层的执行位置"发力, 不互相借用:
  decision (损失/标量)  -> GRPO 组内优势, 只对 logits
  feature  (反传/hook)   -> 逐层特征 KL, 梯度直接灌进中间层
  weight   (post-step)   -> ε-球投影, 不是损失, 发生在 opt.step() 之后

三条纪律:
  1. 任一机制缺资源(没有 T_hist、组内无差异、tap 名非法) 时, **关掉该项并记一条
     日志**, 不静默退化、不伪造损失;
  2. 教师一律 no_grad + eval, 学生梯度只从学生自己的前向图来;
  3. 每项损失都可单独归零, 用于"机制缺失对照"(§22 要求机制全保留、只做缺失对照)。
"""

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .teachers import TeacherPool
from .views import SUPPORTED, make_views, view_diversity
from ..quantization.quant_layers import quant_bypass


class _TapCapture:
    """临时挂 hook 抓指定层的输出(avg_pool 抓 linear 的输入)。"""

    # tap 名 -> (在模型上的属性名, "output" | "input")
    SPEC = {
        "layer1": ("layer1", "output"),
        "layer2": ("layer2", "output"),
        "layer3": ("layer3", "output"),
        "layer4": ("layer4", "output"),
        "avg_pool": ("linear", "input"),
    }

    def __init__(self, model, names):
        self.model = model
        # 除 SPEC 白名单外, 允许任意子模块路径(如 "layer2.0" / "layer3.2"),
        # 走 named_modules 解析, 默认抓该模块的 output。block 级蒸馏靠这条。
        mods = dict(model.named_modules())
        self._resolved = {}
        for n in names:
            if n in self.SPEC:
                attr, kind = self.SPEC[n]
                if hasattr(model, attr):
                    self._resolved[n] = (getattr(model, attr), kind)
            elif n in mods and n != "":
                self._resolved[n] = (mods[n], "output")
        self.names = list(self._resolved)
        self.store = {}
        self.handles = []

    def __enter__(self):
        for n in self.names:
            mod, kind = self._resolved[n]
            if kind == "output":
                h = mod.register_forward_hook(self._mk(n, 0))
            else:
                h = mod.register_forward_pre_hook(self._mk(n, 0))
            self.handles.append(h)
        return self

    def _mk(self, name, idx):
        def hook(_m, inputs, output=None):
            self.store[name] = inputs[idx] if output is None else output
        return hook

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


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


class DistillRuntime:
    def __init__(self, cfg, model, criterion, device, out_dir, model_name, mode,
                 model_factory, log=None, val_loader=None, epochs_total=None, bn_reset=None):
        self.cfg = cfg
        self.model = model
        self.criterion = criterion
        self.device = device
        self.log = log or (lambda tag, msg: None)
        self._warned = set()
        self.step = 0
        self.out_dir = out_dir          # hard_bank 等落盘用(以前只传不存)
        # 强度调度 driver=progress 的分母: joint 段总期数。None 时退回按稀疏度。
        self._epochs_total = int(epochs_total) if epochs_total else None
        self._driver_logged = set()

        # 特征蒸馏模式。chan_kl 保持历史行为；attention/mgd/rkd 是 11-19 的
        # 特征层候选。MGD 的 generator 只在训练期存在，不进入模型 state_dict。
        self._feature_mode = str(cfg["feature"].get("mode", "chan_kl"))
        self._mgd_gens = {}
        self._mgd_opts = {}
        self._mgd_zero = {}                    # partial 空转护栏的连续零计数
        self._adv_neg_streak = 0               # 提前预警: 连续采样点 adv_pos<0.5 的次数
        # 多教师特征权重: CKA softmax + floor。默认关闭, 保持单教师历史行为。
        tw = (cfg["feature"].get("teacher_weight") or {})
        self._tw_on = bool(tw.get("enabled"))
        self._tw_mode = str(tw.get("mode", "cka"))
        self._tw_tau = max(1e-6, float(tw.get("temperature", 0.1)))
        self._tw_floor = max(0.01, float(tw.get("floor", 0.05)))
        self._tw_ema = max(0.0, min(1.0, float(tw.get("ema", 0.9))))
        self._tw_every = max(1, int(tw.get("every_steps", 100)))
        self._tw_cache = {}
        self._tw_ema_scores = {}
        self._tap_ema = {}                     # 逐 tap 量级归一化(feature.tap_norm)
        self._tap_ema_init = {}                # 该 tap 首次观测到的原始量级(tap_norm.ref_floor 用)
        self._feat_scale_anchor = None         # 本期的特征项倍率锚点(scale_guard)
        self._feat_scale_prev = None           # 上一期的锚点(限制单期增长倍数)
        self._feat_raw_ema = None              # 特征项原始量级 EMA(collapse_guard 用)
        self._feat_skip_streak = 0          # 特征项连续被 guard 跳过的步数(explode_recover_steps 用)
        self._feat_want_prev = None            # 上一检查步的 want(环比突变告警用)

        # F10 强度脉冲: 剪枝事件(支撑集刚变)之后 N 步内把 target_ratio 抬到 peak 倍。
        # 记的是事件发生的 step, 不用递减计数, 免得和 ramp 的账混在一起。
        self._prev_sparsity = None
        self._pulse_step = None
        self._s2h_first = True                  # S2H: 首步必算一次(step=0 能被 every 整除)
        self._tw_epoch = None
        self._tw_log_every = max(1, int(tw.get("log_every_epochs", 1)))
        self._tw_signal_path = os.path.join(out_dir, "teacher_signals.jsonl")
        self._tw_epoch_accum = {}

        # 权重投影的谱几何(S1/S2/S3, 默认 none = 旧行为逐位不变):
        #   radius    = 用谱范数 σ_max 代替 Frobenius 判越界/钳制(整体等比缩放不变)
        #   ellipsoid = 逐右奇异方向给相对预算 ε·σ_j(大奇异方向预算大、零空间预算小)
        #   subspace  = 在 ellipsoid 之上只允许前 r 个奇异方向动, 其余直接置零
        # 基在 commit(剪枝结构变化)时重算一次, 每步只做 2~3 次小 matmul。
        _sp = (cfg["weight"].get("spectral") or {})
        self._spec_mode = str(_sp.get("mode", "none") or "none")
        self._spec_rank_ratio = min(1.0, max(1e-3, float(_sp.get("rank_ratio", 0.99) or 0.99)))
        self._spec_iters = max(1, int(_sp.get("power_iters", 6) or 6))
        self._spec_min_dim = max(2, int(_sp.get("min_dim", 8) or 8))
        # mask_inner: 剪枝层(被剪通道置零)此前被 valid 判据整层跳过, 谱约束射程为 0。
        # 打开后改为"在存活行子矩阵上"做同一套投影: 锚受限谱 A_s = anchor[keep],
        # 被投影量 W_s = W[keep], 零行保持零(不撤销剪枝)。
        self._spec_mask_inner = bool(_sp.get("mask_inner", False))
        self._spec_cache = {}
        self._spec_refresh = True
        if self._spec_mode != "none":
            self.log("DISTILL", f"[W-SPEC] 投影几何={self._spec_mode} "
                                f"rank_ratio={self._spec_rank_ratio} "
                                f"iters={self._spec_iters} min_dim={self._spec_min_dim} "
                                f"mask_inner={self._spec_mask_inner}")

        # I1 蒸馏课程: 当前剪枝比例由 train.py 每期递进来(compress dict),
        # 门控只作用于 decision 层。拿不到剪枝比例时**不静默**当成 1.0, 而是记一次警告。
        g = (cfg["decision"].get("gate") or {})
        self._gate_on = bool(g.get("enabled"))
        self._gate_mode = str(g.get("mode", "hard"))
        self._gate_max = float(g.get("max_sparsity", 0.10))
        self._gate_driver = str(g.get("driver", "sparsity"))
        self._gate_max_progress = float(g.get("max_progress", 0.6))
        self._sparsity = None

        self.pool = TeacherPool(cfg, model, out_dir, model_name, mode, device,
                                model_factory, log=self.log, val_loader=val_loader,
                                bn_reset=bn_reset)

        # 特征取点校验: 写成不存在的层名会被 _TapCapture 静默过滤掉, 特征层整项
        # 就悄悄不生效了(实测 avp_pool 曾与 layer3 等价, 也是同类问题的变体)。
        if cfg["feature"]["enabled"]:
            mods = dict(model.named_modules())
            # taps=["auto"]: 按 feature.tap_level 展开(stage=各 stage 输出, block=每个 BasicBlock)
            if any(str(t) == "auto" for t in cfg["feature"]["taps"]):
                level = str(cfg["feature"].get("tap_level", "stage"))
                if level == "block":
                    import re as _re
                    taps = sorted(
                        (n for n in mods if _re.fullmatch(r"layer\d+\.\d+", n)),
                        key=lambda n: (int(n.split(".")[0][5:]), int(n.split(".")[1])))
                else:
                    taps = [n for n in ("layer1", "layer2", "layer3", "layer4")
                            if n in mods]
                if not taps:
                    raise RuntimeError(
                        f"feature.taps=auto 但按 tap_level={level!r} 在 {model_name} 上展开为空")
                cfg["feature"]["taps"] = taps
            bad = [n for n in cfg["feature"]["taps"]
                   if not ((n in _TapCapture.SPEC and hasattr(model, _TapCapture.SPEC[n][0]))
                           or (n not in _TapCapture.SPEC and n in mods))]
            if bad:
                raise RuntimeError(
                    f"feature.taps 里有当前模型取不到的层: {bad}; "
                    f"{model_name} 上可用的是 {sorted(_TapCapture.SPEC)} 或子模块路径 "
                    f"(如 layer2.0, 共 {len(mods)} 个模块)")

        # 参数层锚点: pre_compression = 挂载时刻(即 joint 段开始的压缩结构)
        # rolling(W1) = 每期把锚点滚到"上期结束时的权重", 半径按棘轮跟上期实测偏离
        self.anchor = {}
        self._w_dev_prev = None
        # eps_auto 用: 单步相对位移的 EMA + "上一步权重快照"。
        # 固定 epsilon0 是"相对累积漂移"预算, 但它与优化器步长脱钩: Adam lr1e-3
        # 下单步才 0.2%, SGD lr0.01 下单步 1.6%, 同一个 1% 的球对后者等于每一步
        # 都把 44 个张量全钳住(实测 w_viol=44/44), 训练被冻住 —— 不是"球失效",
        # 是"球太紧"。eps_auto 让半径按实测单步位移自动缩放。
        self._w_step_ema = None
        self._w_prev_clone = None
        if cfg["weight"]["enabled"]:
            self.anchor = {n: p.detach().clone()
                           for n, p in model.named_parameters() if p.numel() > 0}
            # 投影每步都要核对 197 个张量。逐个张量调 .norm().item() / .sum().item()
            # 等于每步 394 次 GPU 同步, 实测 proj 段与 batch 无关地恒定 53 ms/step
            # (B=128 与 B=256 都是 53 ms)。改成: 锚点侧算一次存成张量, 每步用
            # _foreach_norm / stack 批量算, 只留一次 .tolist() 取值。
            _q_keys = ("d_quant", "t_quant", "q_m")
            # 只把权重类张量纳入 ε-球: d_quant/t_quant/q_m 的范数只有 1e-5~1e0,
            # 相对约束 ||Δ|| <= ε||w|| 会把它们直接冻死(位宽因此永远掉不下来);
            # 它们的节奏归 φ/MCSS 管, 不该再套一层投影。
            self._pairs = [(p, self.anchor[n]) for n, p in model.named_parameters()
                           if n in self.anchor and p.numel() > 0
                           and not any(k in n for k in _q_keys)]
            self._anchor_norm_t = torch.stack([a.norm() for _, a in self._pairs])
            self._anchor_nnz_t = torch.stack(
                [torch.count_nonzero(a).double() for _, a in self._pairs])
            self.log("DISTILL", f"参数层锚点已冻结: {len(self.anchor)} 个张量; "
                                f"ε0={cfg['weight']['epsilon0']} "
                                f"schedule={cfg['weight']['schedule']}")

        # 压缩事件后的蒸馏强度缓升。实测(ep17 step0, 第 2 期剪枝刚做完):
        # ref_kl 0.18->0.49、feat_layer3 0.10->0.65、dec 0.55->0.97、r_mean 1.5->0.34,
        # 同期 loss 3.23 / acc 0.25 —— 剪枝瞬间学生分布离教师极远, 一步到位的
        # 强约束等于用旧权重的分布硬拽刚剪完的模型, 会把恢复过程打乱。
        ramp = cfg.get("ramp") or {}
        self.ramp_steps = int(ramp.get("steps", 0)) if ramp.get("enabled") else 0
        self._ramp_left = 0
        self._prev_skip = None
        # commit 探测: 用"剪枝比例变大"而不是 w_skip(nnz 差异)。
        # 实测 W1 全程 240 条 diag 里 w_skip 恒 0、球心一次都没重置 —— 说明
        # nnz 判据在 project 时刻看不到剪枝造成的置零(置零发生在 commit 之后、
        # 又会被后续 step 的更新填回)。剪枝比例由 train.py 每期递一次, 期内恒定,
        # 所以"变大"就是 commit, 不依赖 nnz 这种易受优化器动量干扰的量。
        self._commit_flag = False

        # 机制体检: 每一步(或每 N 步)把各机制的中间量写成 JSONL。
        # 只看 val acc 分不出"机制在空转"和"机制在起作用但被压缩拖住",
        # 组内退化率 / 优势分布 / 逐层偏离量这些量才是判据。
        # 组内退化率 / 优势分布 / 逐层偏离量这些量才是判据。
        j = (cfg.get("diagnostics") or {}).get("jsonl") or {}
        self._jsonl_on = bool(j.get("enabled"))
        self._jsonl_every = max(1, int(j.get("every_steps", 5)))
        self._diag_path = os.path.join(out_dir, "distill_diag.jsonl")

        # 缺 T_hist 时, 依赖它的两项必须真的关掉(不是"算了不报")
        if cfg["feature"]["enabled"] and not self.pool.has_hist:
            self.feature_on = False
            self.log("DISTILL", "feature.enabled=true 但 T_hist 不可用 -> 本次关闭特征层")
        else:
            self.feature_on = cfg["feature"]["enabled"]
        if cfg["decision"]["ref_kl"]["enabled"] and not self.pool.has_hist:
            self.ref_on = False
            self.log("DISTILL", "ref_kl.enabled=true 但 T_hist 不可用 -> 本次关闭 ref 位")
        else:
            self.ref_on = cfg["decision"]["ref_kl"]["enabled"]
        # ref 位口径: legacy(旧, 塞进 dec) | gap(独立项 + 教师门控 + beta 退火)
        self._ref_mode = str(cfg["decision"]["ref_kl"].get("mode", "legacy") or "legacy").lower()
        # 性能: 特征层每步要额外跑一次学生前向 + 一次教师前向, 这是 84~90s/期的主要成本。
        # every_steps>1 只在每 N 步施加特征项(默认 1 = 与原行为逐字节一致)。
        self._feat_every = max(1, int(cfg["feature"].get("every_steps", 1) or 1))

        self.log("DISTILL", f"运行时就绪: decision={cfg['decision']['enabled']} "
                            f"feature={self.feature_on}({self._feature_mode}) "
                            f"weight={cfg['weight']['enabled']} "
                            f"| {self.pool.describe()}")

    def set_epoch(self, epoch):
        """每个 epoch 开始前调用: dynamic 教师池刷新到上一 epoch 的快照。"""
        self._tw_epoch = int(epoch)
        self.pool.refresh(self._tw_epoch)
        # scale_guard: 每期重新算一次倍率锚点(期内固定), 见 _feature_loss_v2
        # 上一期结束时的锚点作为本期的"上期倍率", 供跨期增长限制使用。
        # track=epoch 时数值与旧实现完全一致(旧实现把 prev 写在锚点创建处)。
        if self._feat_scale_anchor is not None:
            self._feat_scale_prev = self._feat_scale_anchor
        self._feat_scale_anchor = None

    def _teacher_type(self, ep):
        if self.pool._dense is not None and ep == self.pool._dense[0]:
            return "dense"
        if self.pool._dense is not None:
            others = [e for e, _ in self.pool.hist if e != self.pool._dense[0]]
            if others:
                return "nearest" if ep == max(others) else "random"
        return "hist"

    def _record_tw(self, ep, cka, weight, tap_losses):
        if not self._tw_on:
            return
        epoch = self._tw_epoch or 0
        d = self._tw_epoch_accum.setdefault(epoch, {"n": 0, "teachers": {}})
        d["n"] += 1
        t = d["teachers"].setdefault(ep, {
            "cka": [], "weight": [], "loss": {}})
        t["cka"].append(float(cka))
        t["weight"].append(float(weight))
        for name, value in tap_losses.items():
            t["loss"].setdefault(name, []).append(float(value))

    def flush_teacher_signals(self, epoch, student_acc=None, sparsity=None,
                              val_acc=None):
        """把当前 epoch 的 CKA/权重/逐 tap 特征损失写成一行 JSONL。"""
        if not self._tw_on:
            return
        d = self._tw_epoch_accum.pop(int(epoch), None)
        if not d or d["n"] <= 0:
            return
        if int(epoch) % self._tw_log_every != 0:
            return
        rows = []
        for ep, t in sorted(d["teachers"].items(), key=lambda kv: kv[0]):
            cka = sum(t["cka"]) / max(len(t["cka"]), 1)
            w = sum(t["weight"]) / max(len(t["weight"]), 1)
            losses = {k: sum(v) / max(len(v), 1) for k, v in t["loss"].items()}
            rows.append({
                "epoch": int(epoch),
                "sparsity": None if sparsity is None else round(float(sparsity), 6),
                "student_acc": None if student_acc is None else round(float(student_acc), 6),
                "val_acc": None if val_acc is None else round(float(val_acc), 6),
                "teacher_epoch": int(ep),
                "teacher_type": self._teacher_type(ep),
                "teacher_acc": None,
                "teacher_gap": None,
                "cka_mean": round(cka, 6),
                "weight": round(w, 6),
                "feature_loss": {k: round(v, 8) for k, v in losses.items()},
            })
        os.makedirs(os.path.dirname(self._tw_signal_path), exist_ok=True)
        with open(self._tw_signal_path, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ================= 三项损失 =================
    def extra_loss(self, X, y, clean_logits, compress=None, phase=None):
        """返回 (总计损失, 统计字典)。没有任何机制生效时返回 (None, {})。"""
        total = None
        stats = {}
        # 步内教师前向缓存: 生命周期由 _teacher_forward 按 self.step 门控(跨步自动清空)
        if compress is not None:
            try:
                _sp = float(compress.get("sparsity"))
            except (TypeError, ValueError, AttributeError):
                _sp = None
            self._on_compress_probe(_sp)


        # 性能: 门控归零(gate==0)时决策层权重本来就是 0, 但旧实现仍要跑
        # G*B 增强视图学生前向 + 教师前向 + reward, 才能把 dec 乘成 0 —— 纯空转。
        # 这里把门控判定提到分支前: 归零直接跳过(默认走快路径)。
        # 需要保留 D_group/all_right 等诊断量做离线分析时, 把 config 的
        # diagnostics.probe_gated.enabled 打开, 退化为旧行为。
        if self.cfg["decision"]["enabled"]:
            _gate_now = self._gate_scale()
            if _gate_now <= 0.0 and not self._probe_gated_enabled():
                stats["gate"] = 0.0
                stats["gate_spars"] = (-1.0 if self._sparsity is None
                                       else float(self._sparsity))
                stats["dec_skip"] = 1.0
            else:
                dec, dstats = self._decision_loss(X, y, clean_logits)
                stats.update(dstats)
                if dec is not None:
                    total = dec if total is None else total + dec

        # ref 位 gap 口径: 独立项, 不进 dec、不被 gate 缩放
        if self.ref_on and self._ref_mode == "gap":
            rk, rstats = self._ref_kl_gap(X, y, clean_logits)
            stats.update(rstats)
            if rk is not None:
                total = rk if total is None else total + rk

        # F7: EMA 教师每步跟一次(在本步的教师前向之前更新, 教师看到的是上一步的 EMA)
        if self.pool is not None:
            self.pool.step_ema(self.step)

        if self.feature_on and (self.step % self._feat_every == 0):
            ce_ref = None
            tr = float(self.cfg["feature"].get("target_ratio", 0.0) or 0.0)
            if tr > 0:
                with torch.no_grad():
                    ce_ref = float(self.criterion(clean_logits, y).detach())
            # 同上: feature.schedule 归零后仍会先跑一次学生前向 + 一次教师前向
            # (带 tap 捕获) 再在末尾乘 0, 这是 joint 期 84~90s/期的主要成本之一。
            if self._feature_schedule() <= 0.0 and not self._probe_gated_enabled():
                stats["feat_skip_gate"] = 1.0
            else:
                feat, fstats = self._feature_loss(X, ce_ref=ce_ref)
                stats.update(fstats)
                if feat is not None:
                    total = feat if total is None else total + feat

        # F6 S2H: soft(关量化) -> hard(量化) 的自身一致性。与"教师"无关, 所以不依赖
        # T_hist, 也不受教师准入影响; 每 every_steps 一次(两次前向的成本)。
        _s2h = (self.cfg["feature"].get("s2h") or {})
        if _s2h.get("enabled") and self.feature_on:
            _every = max(1, int(_s2h.get("every_steps", 20)))
            if self.step % _every == 0 or self._s2h_first:
                self._s2h_first = False
                with torch.no_grad():
                    _ce = float(self.criterion(clean_logits, y).detach())
                s2h, sstats = self._s2h_loss(X, _ce, phase)
                stats.update(sstats)
                if s2h is not None:
                    total = s2h if total is None else total + s2h

        # W3 软球: 越界量用平方惩罚回拉(而不是每步事后硬投影)。相对化后再平方,
        # 所以与张量范数量级无关; 只有超出 eps 的部分产生梯度, 界内不受影响。
        _w = self.cfg["weight"]
        if _w["enabled"] and _w.get("mode", "hard") == "soft" and self.anchor:
            _eps = float(_w["epsilon0"])
            _beta = float(_w.get("soft_beta", 0.05))
            _an = self._anchor_norm_t
            # 相对越界量对小范数张量没有意义(||a||~1e-4 时 limit=5e-6, 一点漂移
            # 就让比值上千, 平方后直接把 loss 打成 NaN)。所以只约束 ||a||>1e-3 的张量,
            # 并把比值 clamp 到 [0,3], 再**取均值**而不是求和 —— 与张量个数、范数量级解耦。
            _valid = _an > 1e-3
            _dn = torch.stack(torch._foreach_norm([p - a for p, a in self._pairs], 2.0))
            # 与硬投影同一条判据: 结构被剪枝改过(nnz 变了)的张量不算"漂移",
            # 惩罚它等于把剪枝撤销(joint 段每步会误伤 ~43 个张量)。
            _nnz = torch.stack([torch.count_nonzero(p).double() for p, _ in self._pairs])
            _valid = _valid & (_nnz == self._anchor_nnz_t)
            _limit = (_eps * _an).clamp(min=1e-12)
            _rel = (_dn / _limit - 1.0).clamp(min=0.0, max=3.0)
            _rel = torch.where(_valid, _rel, torch.zeros_like(_rel))
            _denom = _valid.sum().clamp(min=1).to(_rel.dtype)
            pen = _beta * (_rel * _rel).sum() / _denom
            stats["w_soft"] = float(pen.detach())
            _ratio = torch.where(_valid, _dn / _an.clamp(min=1e-12), torch.zeros_like(_dn))
            stats["w_rel_p90"] = float(torch.quantile(_ratio, 0.9)) if _ratio.numel() >= 2 else 0.0
            total = pen if total is None else total + pen

        # W4 量化球: 罚"潜在权重离 8bit 量化格点有多远"。STE 只把梯度直通过去,
        # 对"权重漂到格点之间"没有任何约束; 这里直接罚 |w - Q(w)| 的超额部分,
        # 等于把 fake-quant 误差本身当正则 —— 与教师无关, 也不需要球心。
        if _w["enabled"] and _w.get("mode", "hard") == "quant" and self._pairs:
            _bits = int(_w.get("quant_bits", 8) or 8)
            _beta = float(_w.get("quant_beta", 0.5))
            _delta = float(_w.get("quant_delta", 0.0) or 0.0)
            _qmax = float(2 ** (_bits - 1) - 1)
            _terms, _rels = [], []
            _means = []
            for p, _a in self._pairs:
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
            if _terms:
                pen4 = _beta * torch.stack(_terms).mean()
                stats["w_quant"] = float(pen4.detach())
                stats["w_qres_max_q"] = max(_rels)   # 0.5=刚好落在两格点中间, 越小越贴格点
                stats["w_qres_mean_q"] = float(torch.stack(_means).mean())
                total = pen4 if total is None else total + pen4

        # 视图的随机种子跟着 step 走: 种子恒定时每步生成的是同一批视图,
        # 组内多样性会退化成"只有一张图", 优势也跟着退化。
        self.step += 1

        # 压缩事件后的强度缓升: 0 -> 1 线性升满 ramp_steps 步
        scale = self._ramp_scale()
        if scale < 1.0 and total is not None:
            total = total * scale
            stats["ramp"] = scale
        if self._ramp_left > 0:
            self._ramp_left -= 1
        # 机制体检 JSONL(diagnostics.jsonl): 之前只有 _jsonl_on 开关, emit_diag
        # 从未被调用 -> distill_diag.jsonl 永远不生成, 属于假开关。这里在每步
        # 统计落齐后调用一次(关闭时 emit_diag 首行即 return, 零开销)。
        self.emit_diag(self._tw_epoch or 0, self.step, stats)
        return total, stats

    def _progress_frac(self):
        """joint 段训练进度 [0,1]; 拿不到总期数时返回 None。"""
        if not self._epochs_total or self._tw_epoch is None:
            return None
        return max(0.0, min(1.0, float(self._tw_epoch) / float(self._epochs_total)))
    
    def _probe_gated_enabled(self):
        """归零快路径是否退化为"照常计算只为拿诊断量"。默认 False(省算力)。"""
        v = getattr(self, "_probe_gated_flag", None)
        if v is None:
            dg = self.cfg.get("diagnostics") if isinstance(self.cfg, dict) else None
            v = bool((((dg or {}).get("probe_gated") or {}).get("enabled", False)))
            self._probe_gated_flag = v
        return v

    def _gate_scale(self):
        """I1: 按压缩进度缩放蒸馏强度; 未开或拿不到剪枝比例时恒 1.0。"""
        if not self._gate_on:
            return 1.0
        if self._sparsity is None and self._gate_driver != "progress":
            self._warn_once("gate_nostate",
                            "decision.gate.enabled=true 但拿不到当前剪枝比例 -> 门控按 1.0 处理")
            return 1.0
        if self._gate_driver == "progress":
            prog = self._progress_frac()
            if prog is None:
                self._warn_once("gate_noprog",
                                "gate.driver=progress 但拿不到总期数 -> 门控按 1.0 处理")
                return 1.0
            mx = max(self._gate_max_progress, 1e-6)
            if self._gate_mode == "hard":
                return 0.0 if prog >= mx else 1.0
            return max(0.0, 1.0 - prog / mx)
        s = float(self._sparsity)
        mx = max(self._gate_max, 1e-6)
        if self._gate_mode == "hard":
            return 0.0 if s >= mx else 1.0
        return max(0.0, 1.0 - s / mx)

    def _on_compress_probe(self, _sp):
        """剪枝比例跳变 == 刚 commit。

        剪枝比例由 train.py 每期递一次, 期内恒定, 所以"变大"就是"这一期刚剪过"。
        它同时驱动三件事: F10 强度脉冲、weight 球心重置、以及 weight 层关闭时的
        ramp 缓升。抽成方法是为了能在 CPU 上单测(不依赖模型/前向)。
        """
        if _sp is None:
            self._sparsity = None
            return
        if self._prev_sparsity is not None and _sp > self._prev_sparsity + 1e-9:
            self._pulse_step = self.step
            self._commit_flag = True   # 结构刚变过: 球的球心该跟过去
            # ramp 的探测源原本只有 weight 层的 w_skip(_note_event), weight 层关闭
            # 时那个函数一次都不会被调用 -> 缓升永不触发(corr_only/noref 实测 0 次)。
            # 这里复用同一处跳变, 只在 weight 层关闭时接管, weight 开着的臂不受影响。
            if self.ramp_steps > 0 and not self.cfg["weight"]["enabled"]:
                self._ramp_left = self.ramp_steps
                self.log("DISTILL",
                         "检测到压缩事件(sparsity %.4f->%.4f), 蒸馏强度按 %d 步缓升"
                         % (self._prev_sparsity, _sp, self.ramp_steps))
        self._prev_sparsity = _sp
        self._sparsity = _sp

    def _ramp_scale(self):
        """当前蒸馏强度系数; 非事件期恒 1.0。"""
        if self.ramp_steps <= 0 or self._ramp_left <= 0:
            return 1.0
        return max(0.0, 1.0 - self._ramp_left / float(self.ramp_steps))

    def _note_event(self, skipped):
        """用 w_skip 的增长探测压缩事件(支撑集变了 == 刚剪过)。"""
        if self.ramp_steps <= 0:
            return
        prev = self._prev_skip
        self._prev_skip = skipped
        if prev is None:
            return
        if skipped > prev:
            self._ramp_left = self.ramp_steps
            self.log("DISTILL", f"检测到压缩事件(w_skip {prev}->{skipped}), "
                                f"蒸馏强度按 {self.ramp_steps} 步缓升")

    # ---- 决策层: GRPO 组内优势 ----
    def _decision_loss_teacher(self, X, y, clean_logits):
        """组内成员 = 教师池: 教师输出即"多个采样", 优势衡量教师间的判断分歧。

        与 augment 组的区别: 增强视图只能测"同一组权重在不同视图上是否一致"(表征一致性),
        教师组的成员是**不同模型**在同一干净样本上的判断, 优势直接表达"这个样本在教师
        之间有没有争议、哪个教师的判断更可靠" —— 这才是 GRPO 的组语义:
          R_{i,t} = 1[p_t(x_i)==y_i],  adv = R - mean_t R(去掉组内平均 -> 全一致时恒 0),
          w = relu(adv)(只让"比平均更对"的教师拉学生), 全错样本 mask 掉。
        教师全一致 -> adv=0 -> 该样本不产生梯度; 教师吵 -> 双方各拿 ±, 只有对的那支留下。
        """
        d = self.cfg["decision"]
        tg = d.get("teacher_group") or {}
        T = float(tg.get("temp", 2.0))
        need = int(tg.get("min_teachers", 2) or 2)
        hist = list(self.pool.hist or [])
        if len(hist) < need:
            self._warn_once("tg_few",
                            f"group_mode=teacher 需要 >= {need} 个历史教师, 当前 {len(hist)} -> 跳过决策层")
            return None, {}
        with torch.no_grad():
            logT, right = [], []
            for ep, t in hist:
                lg, _ = self._teacher_forward(t, X)
                logT.append(F.log_softmax(lg.detach() / T, dim=1))
                right.append((lg.argmax(1) == y).float())
        R = torch.stack(right, dim=1)                          # [B, Th] 0/1
        adv = R - R.mean(dim=1, keepdim=True)                  # GRPO 组内中心化
        if bool(tg.get("normalize_std", False)):
            adv = adv / (R.std(dim=1, keepdim=True) + 1e-6)
        w = F.relu(adv)                                        # 只保留正优势教师

        # ---- 样本筛选(全部可调, 不再写死) ----
        # 三档 mask 各自独立, 顺序无关(都是与):
        #   all_right  : 教师全对 —— 组内无分歧, relu(adv) 本来就恒 0, 这里显式剔除是为了
        #                不让它占分母; need_student=true 时再要求"学生也已答对"(纯冗余样本)。
        #   student_right: 学生已答对的样本整体剔除(只教学生还不会的), 与教师判断无关。
        #   all_wrong  : 教师全错。默认**不再强制 mask**, 保留这些样本(它们权重恒 0, 不进损失),
        #                可同时写进 hard_bank 供后期当训练样本用。
        mk = tg.get("mask") or {}
        pred_s = clean_logits.argmax(1)
        stu_right = (pred_s == y)
        all_right = (R.min(dim=1).values > 0.5)
        all_wrong = (R.max(dim=1).values < 0.5)
        keep = torch.ones_like(w[:, 0])
        if bool(mk.get("all_right", True)):
            _need_stu = bool(mk.get("all_right_need_student", True))
            keep = keep * (~(all_right & (stu_right if _need_stu else torch.ones_like(stu_right)))).float()
        if bool(mk.get("student_right", False)):
            keep = keep * (~stu_right).float()
        if bool(mk.get("all_wrong", False)):
            keep = keep * (~all_wrong).float()
        w = w * keep.view(-1, 1)

        # hard_bank: 教师全错 = 现有教师集合集体不会的样本, 对"后期加教师/加样本"最有价值。
        _bank_n = self._hard_bank(X, y, all_wrong, tg)
        logp_s = F.log_softmax(clean_logits / T, dim=1)
        kl = torch.stack([F.kl_div(logp_s, lt, reduction="none", log_target=True)
                          .sum(1) for lt in logT], dim=1)      # [B, Th]
        num = (w * kl).sum()
        den = w.sum().clamp_min(1.0)
        loss = (T * T) * (num / den)
        if not torch.isfinite(loss):
            return None, {}
        stats = {
            "dec": float(loss.detach()),
            "dec_tg": float(loss.detach()),
            "tg_n": float(len(hist)),
            "tg_adv_mean": float(w.mean()),
            "tg_contested": float((w.sum(1) > 0).float().mean()),   # 组内确有分歧的样本比例
            "tg_disagree": float((R.min(1).values != R.max(1).values).float().mean()),
            "tg_all_right": float(all_right.float().mean()),
            "tg_all_wrong": float(all_wrong.float().mean()),
            "tg_stu_right": float(stu_right.float().mean()),
            "tg_keep": float(keep.mean()),
            "tg_bank": float(_bank_n),
            "tg_r_mean": float(R.mean()),
        }
        return loss, stats

    def _hard_bank(self, X, y, all_wrong, tg):
        """把"教师全错"的样本落盘, 后期可当训练样本/加教师用。

        只在 hard_bank.enabled 且每 every_steps 步存一份, 份数上限 max_dumps;
        save_tensors=false 时只记数量与标签分布(不占磁盘)。
        """
        hb = (tg.get("hard_bank") or {})
        if not bool(hb.get("enabled", False)) or not bool(all_wrong.any()):
            return 0
        _ev = max(1, int(hb.get("every_steps", 100) or 100))
        if int(self.step) % _ev != 0:
            return 0
        _n = int(all_wrong.sum())
        if bool(hb.get("save_tensors", False)):
            _dir = os.path.join(self.out_dir, "hardbank")
            _cnt = getattr(self, "_hb_dumps", 0)
            if _cnt < int(hb.get("max_dumps", 20) or 20):
                os.makedirs(_dir, exist_ok=True)
                torch.save({"step": int(self.step),
                            "x": X[all_wrong].detach().cpu(),
                            "y": y[all_wrong].detach().cpu()},
                           os.path.join(_dir, f"hard_step{int(self.step)}.pt"))
                self._hb_dumps = _cnt + 1
        if int(self.step) % (_ev * 10) == 0 or _n >= 16:
            print(f"[HARD-BANK] step={int(self.step)} n={_n}/{X.size(0)}", flush=True)
        return _n

    def _decision_loss(self, X, y, clean_logits):
        d = self.cfg["decision"]
        # 决策层降频(默认 1 = 不变)。跳过时与本模块其它 every_steps 项一致:
        # 返回 (None, {}), 由 extra_loss 只跳过本项, 不影响其它蒸馏项。
        _every = max(1, int(d.get("every_steps", 1) or 1))
        if _every > 1 and (int(self.step) % _every != 0):
            return None, {}
        rw = d["reward"]
        # group_mode=teacher: 组内成员换成教师池(教师输出即"多个采样")。
        if str(d.get("group_mode", "augment")) == "teacher":
            return self._decision_loss_teacher(X, y, clean_logits)
        unknown = [m for m in d["augment_modes"] if m not in SUPPORTED]
        if unknown:
            self._warn_once("bad_modes",
                            f"augment_modes 里有未实现的算子 {unknown}, 已忽略; "
                            f"支持 {sorted(SUPPORTED)}")
        # 模式分派: soft_distill 不走 reward/advantage, 也不看 group 内名次。
        _dmode = str(d.get("mode", "pg"))
        if _dmode == "soft_distill":
            _every = max(1, int((d.get("soft_distill") or {}).get("every_steps", 1)))
            if _every > 1 and (int(self.step) % _every != 0):
                return None, {}
        views = make_views(X, d["augment_modes"], d["severity"],
                           group_size=int(d["group_size"]), seed=self.step)
        if len(views) < 2:
            self._warn_once("no_aug",
                            "augment_modes 只有 identity, 组内无差异 -> 决策层损失跳过")
            return None, {}

        clean_pred = clean_logits.argmax(1).detach()
        # P1 优化: G 个视图在 batch 维拼成一份, 一次前向一次反传后再按 G 切分。
        # 之前逐视图前向要保留 G 张独立的前向图, 实测 joint 单步 1.95s(warmup 是
        # 0.17s); 拼 batch 后图数从 ~10 降到 2, 是这笔开销的主要来源。
        batch = X.size(0)
        G = len(views)
        xs = torch.cat([v for _, v in views], dim=0)         # [G*B, C, H, W]
        with _bn_eval(self.model, str(d.get("view_bn", "eval"))):
            out_all = _logits(self.model(xs)).view(G, batch, -1)

        if _dmode == "soft_distill":
            # 教师 = 干净视图(views[0] 恒为 identity)在同一 BN 模式下的分布。
            # 用 out_all[0] 而不是 clean_logits: clean_logits 是训练模式 BN 的,
            # 两者混用会把"BN 模式差"当成增强偏移一路拉。
            _sd = d.get("soft_distill") or {}
            T = float(_sd.get("temp", 2.0))
            _tmode = str(_sd.get("teacher", "self"))
            if _tmode == "hist" and self.pool.has_hist:
                # 历史教师(压缩前的 FP32 ep100)在同一视图上给目标: 断开"自己教自己"。
                with torch.no_grad():
                    _tmodel = self.pool.primary_hist()
                    _t_logits, _tf = self._teacher_forward(_tmodel, xs[:batch])
                    t_logp = F.log_softmax(_t_logits.detach() / T, dim=1)
                _tmode_used = "hist"
            else:
                with torch.no_grad():
                    t_logp = F.log_softmax(out_all[0].detach() / T, dim=1)
                _tmode_used = "self" if _tmode == "self" else "self(fallback)" 
            v_logp = F.log_softmax(out_all / T, dim=2)          # [G, B, C]
            kl = F.kl_div(v_logp.reshape(-1, v_logp.size(2)),
                          t_logp.repeat(int(v_logp.size(0)), 1),
                          reduction="batchmean", log_target=True)
            dec = (T * T) * kl
            am = out_all.argmax(2)                              # [G, B]
            Cb = (am == y.view(1, -1)).float()
            return dec, {
                "dec": float(dec.detach()),
                "kl": float(kl.detach()),
                "sd_temp": T,
                "sd_teacher": _tmode_used,
                "r_mean": float(Cb.mean()),
                # D_group 口径不变: 组内 argmax 全一致的比例(这里直接用预测而非 reward)
                "D_group": float((am.min(dim=0).values == am.max(dim=0).values)
                                 .float().mean()),
                "adv_std": 0.0, "adv_zero": 0.0, "adv_mean": 0.0, "adv_pos": 0.0,
                "r_std": float(Cb.std(dim=0).mean()),
                "all_right": float((Cb.min(dim=0).values > 0.5).float().mean()),
                "all_wrong": float((Cb.max(dim=0).values < 0.5).float().mean()),
                "view_div": view_diversity(views),
            }

        # KL reward 需要 cf 的 logits(不只 argmax), 前向条件放宽:
        # teacher_agreement>0 或 teacher_kl>0 任一成立且 cf 可用。
        _kl_w = float(rw.get("teacher_kl", 0.0))
        _kl_T = float(rw.get("kl_temp", 2.0))
        _need_cf = (rw["teacher_agreement"] > 0 or _kl_w > 0) and self.pool.has_cf
        cf_logits = None
        if _need_cf:
            with torch.no_grad():
                _cf_out = _logits(self.pool.cf(xs)).view(G, batch, -1)
            # 教师影子自己是否判对: T 路合取门要用(与 clean_consistency 同款逻辑)
            pred_cf_all = _cf_out.argmax(2)
            cf_right = (pred_cf_all == y.view(1, -1))
            if _kl_w > 0:
                cf_logits = _cf_out
        else:
            pred_cf_all = None
            cf_right = None

        corr, t_ag, k_ag, marg, kls = [], [], [], [], []
        logps = []
        # M2 / ConsistRoll(arXiv 2606.29812): 一致性奖励必须是"同判 ∧ 两边都判对"的合取。
        # plain 口径下 1[与干净视图同判] 在"干净视图也错"时会白送奖励,
        # 于是"一致地错"构成退化最优; conjunctive 把这一支门控掉。
        conj_consistency = str(rw.get("consistency_mode", "plain")) == "conjunctive"
        conj_teacher = str(rw.get("teacher_agreement_mode", "plain")) == "conjunctive"
        clean_right = (clean_pred == y)
        for gi in range(G):
            out_s = out_all[gi]
            pred_s = out_s.argmax(1)
            logps.append(F.log_softmax(out_s, dim=1).gather(
                1, y.view(-1, 1)).squeeze(1))
            corr.append((pred_s == y).float().detach())
            # 连续形态: 正确类 logit 与"其它类最大 logit"之差(组内可比), detach 不进梯度
            _y1 = y.view(-1, 1)
            _z_y = out_s.gather(1, _y1).squeeze(1)
            _z_o = out_s.clone()
            _z_o.scatter_(1, _y1, -1e9)
            marg.append((_z_y - _z_o.max(1).values).detach())
            if pred_cf_all is not None:
                ta = (pred_s == pred_cf_all[gi]).float()
                if conj_teacher:
                    # 同判 ∧ 双方都判对: 教师影子也错时"一致地错"不得分
                    ta = ta * ((pred_s == y) & cf_right[gi]).float()
                t_ag.append(ta.detach())
            if rw["clean_consistency"] > 0:
                same = (pred_s == clean_pred).float()
                if conj_consistency:
                    both_right = ((pred_s == y) & clean_right).float()
                    same = same * both_right
                k_ag.append(same.detach())
            if cf_logits is not None:
                # KL 当 reward: 本视图与教师(cf 影子)在**同一视图**上的分布距离, 逐样本。
                # 乘 T^2 与 soft_distill 的 (T*T)*kl 同口径, 不同温度下的量才可比。
                # detach: reward 不进梯度, 梯度只走 logp(与 correctness 路一致)。
                _lt = F.log_softmax(cf_logits[gi] / _kl_T, dim=1).detach()
                _ls = F.log_softmax(out_s / _kl_T, dim=1).detach()
                kls.append(((_lt.exp() * (_lt - _ls)).sum(1) * (_kl_T * _kl_T)).detach())

        C = torch.stack(corr, dim=1)                        # [B, G] 判对 0/1
        # correctness 路形态: binary 用 C(0/1), margin 用 tanh(margin/T) ∈ [-1,1]。
        # 两者都 detach; margin 保留"对/错"方向又给出连续分辨率(默认)。
        _cmode = str(rw.get("correctness_mode", "margin"))
        if _cmode == "margin":
            C_sig = torch.tanh(torch.stack(marg, dim=1) / float(rw.get("margin_temp", 1.0)))
        else:
            C_sig = C
        T = torch.stack(t_ag, dim=1) if t_ag else None       # 与教师影子一致
        K = torch.stack(k_ag, dim=1) if k_ag else None       # 与干净视图一致
        KLm = torch.stack(kls, dim=1) if kls else None       # 逐视图与教师的 KL(越小越像)
        rw_mode = str(rw.get("mode", "binary"))
        decouple = bool(d["advantage"].get("decouple_norm", False))

        # 两路口径拼 R:
        #   binary  —— 旧行为: w×0/1 直接相加
        #   decouple —— E2/GDPO: 每路先在组内做 z-score 再加权。直接加权求和后统一
        #               归一化时, 三路高度相关的组合会塌成同一个 advantage 值
        #               (GDPO, NVIDIA ICML'26: 信号分辨率被吃掉, 严重时训崩)
        if decouple:
            R = torch.zeros_like(C_sig)
            if rw["correctness"]:
                R = R + _group_zscore(C_sig)
            if T is not None:
                R = R + float(rw["teacher_agreement"]) * _group_zscore(T)
            if K is not None:
                R = R + float(rw["clean_consistency"]) * _group_zscore(K)
            if KLm is not None:
                # 组内 z-score 后取负: 只表达"谁更像教师", 量级与压缩深度无关。
                # 不做 z-score 会复现 fixref 的 KL 爆炸(0.167->27.05) -> dec 符号翻转。
                R = R + _kl_w * (-_group_zscore(KLm))
        else:
            R = torch.zeros_like(C_sig)
            if rw["correctness"]:
                R = R + C_sig
            if T is not None:
                R = R + float(rw["teacher_agreement"]) * T
            if K is not None:
                R = R + float(rw["clean_consistency"]) * K
            if KLm is not None:
                # 非 decouple 分支同样必须 z-score(理由同上: 原始 KL 随压缩放大)
                R = R + _kl_w * (-_group_zscore(KLm))

        # E3: 排序式 reward —— 用加权综合分在组内排名, reward = rank/(G-1) ∈ [0,1]
        # (Dr. Seg: 视觉感知任务需要"细粒度、稳定"的 reward, 二值对错分辨率不够)
        rank_score = R
        if rw_mode == "ranked":
            R = _ranked_reward(rank_score)

        adv_mode = d["advantage"]["mode"]
        if adv_mode in ("fixed_ref", "hybrid_ref"):
            # 二值 reward + 组内中心化会让"全对/全错组"的 advantage 恒为 0
            # (gradient starvation, arXiv 2605.07689: 实测 group size=4 时
            # 退化率 0.69, 且真实退化率总是高于 i.i.d. Bernoulli 预测)。
            # fixed_ref 换成"固定参考"、不做组内减均值: 全对组拿到正优势,
            # 全错组拿到负优势, 每一组都有梯度。参考点取理论最大奖励的一半,
            # 使正负对称, 且与 r_mean 的实际尺度无关。
            if rw_mode == "ranked":
                r_ref = 0.5          # ranked 的取值范围本来就是 [0, 1]
            elif decouple:
                r_ref = 0.0          # 每路已组内中心化, 参考点自然是 0
            else:
                r_max = (1.0 * float(rw["correctness"]) + float(rw["teacher_agreement"])
                         + float(rw["clean_consistency"]) + _kl_w)
                r_ref = 0.5 * r_max
            if adv_mode == "hybrid_ref":
                # 纯 fixed_ref 有个致命前提: 它假定组内平均 reward 接近 r_max/2(这里是 1.25)。
                # 实测 r_mean 只有 0.4~0.7, 于是 adv 均值 -0.5 上下, 80%+ 的视图被判成负样本,
                # 决策损失整体去压 logp(y) —— 11-19 的 E1 就是这样 3 期掉到 0.15(随机水平)。
                # hybrid: 组内有差异 -> 组内中心化(信号无偏, 与 positive 模式同源);
                #        组内完全一致(退化组, 梯度饥饿真正发生的地方) -> 才用固定参考点。
                adv = _hybrid_adv(R, r_ref)
            else:
                # 纯固定参考: 仅在 r_mean 确实接近 r_max/2 的场合可用, 否则会全员负优势
                adv = R - r_ref
        else:
            adv = R - R.mean(dim=1, keepdim=True)
        if d["advantage"]["normalize_std"]:
            adv = adv / (R.std(dim=1, keepdim=True) + 1e-6)
        # 232: 对错混合组掩码。全对/全错组在正确性维度上无信息; 若还按 margin 大小给梯度,
        # 模型被推着"更自信"而非"更对"(v168/v169 末期训练集 acc 0.8851->0.8502 为证)。
        _mixed = ((C.min(dim=1).values <= 0.5) & (C.max(dim=1).values >= 0.5)).float()
        if bool(d["advantage"].get("boundary_only", False)):
            adv = adv * _mixed.unsqueeze(1)

        LP = torch.stack(logps, dim=1)                      # [B, G]
        if adv_mode == "positive":
            # §23 的最终形式: 只对正优势项加权, 等价于 -\frac1{|P|}\sum (A_i)_+\log p
            w = F.relu(adv)
            # 4.3 审计: correctness_mode=binary 且只有 correctness 一路时,
            # relu(adv) 对同组所有"判对"视图的权重恒等于 (1-组内均值),
            # 优势只剩"对/错"两档, 等于等权 -> 与"哪支教师更自信"无关。
            # 只提示不改行为(能跑, 但分辨率低); 要细粒度请设 margin(默认)。
            if (_cmode == "binary" and not decouple
                    and T is None and K is None and KLm is None):
                self._warn_once("binary_adv_equal",
                                "reward.correctness_mode=binary 且只有 correctness 一路: "
                                "relu(adv) 对同组所有判对视图等权, 优势等价等权; "
                                "需要细粒度请设 correctness_mode: margin")
        else:
            w = adv
        denom = torch.clamp((w > 0).sum(), min=1) if adv_mode == "positive" \
            else w.numel()
        dec = -(w * LP).sum() / denom
        # 15:46: dec 本身无上界(学生越错 logp 越负, 组内负优势越多量级越大);
        # CIFAR 实测 -0.38 -> -11.6, grad_norm 3.0 -> 54.5, 四条蒸馏臂全部压成随机。
        # 这里给一个显式系数(默认 1.0 = 历史行为逐位一致)。
        _dec_lam = float(d.get("dec_lambda", 1.0))
        if _dec_lam != 1.0:
            dec = dec * _dec_lam

        _kl_mean = float(KLm.mean()) if KLm is not None else 0.0
        _kl_best_ok = (float(C.gather(1, KLm.argmin(dim=1).view(-1, 1)).squeeze(1).mean())
                       if KLm is not None else 0.0)
        stats = {
            "dec": float(dec.detach()),
            "r_mean": float(R.mean()),
            "adv_pos": float((adv > 0).float().mean()),
            "view_div": view_diversity(views),
            # 机制体检用的中间量: 只用精度看不出"组内到底有没有差异",
            # 这两项直接回答 GRPO 在这一步是不是在空转。
            # 容差判定而非精确相等: 同质组(全对/全错/全员同意)的 reward 在 float32 下
            # 仍有 1e-7 级抖动, 精确 == 会把它们误判成"非退化", 于是 D_group 系统性
            # 低于 adv_zero 0.2~2.0 个点(实测 |D-adv_zero| 最大 0.0196)。阈值取 1e-6,
            # 与 adv_zero 的 |adv|<1e-9 判定等价(因为 adv = R - 组内均值)。
            "D_group": float(((R.max(dim=1).values - R.min(dim=1).values)
                              < 1e-6).float().mean()),
            "adv_std": float(adv.std()) if adv.numel() > 1 else 0.0,
            "adv_mean": float(adv.mean()),
            "adv_zero": float((adv.abs() < 1e-9).float().mean()),
            # 二值 reward + 组内中心化时 adv==0 <=> 组内 reward 全同 <=> D_group,
            # 两个日志字段是同一个量(逐行验证过), 别当成"两个症状"来读。
            # r_gap 才是"组内到底差多少"的真实分辨率: 二值下只有 {0,1} 两档,
            # margin/ranked 才有连续梯度。
            "r_gap": float((R.max(dim=1).values - R.min(dim=1).values).mean()),
            "c_mode": _cmode,   # binary|margin: 读日志时区分口径(字符串, 不进数值统计)
            # KL reward 的两项体检:
            #   kl_r      —— 平均 KL(越小越像教师, 只作趋势看, 不进数值统计口径)
            #   kl_best_ok—— "组内 KL 最小的视图是否也判对"的比例。接近 1 说明 KL 与
            #                correctness 同向, 奖励只是在给本来就对的视图再加权(组不会
            #                变多样, D_group 不降反升) —— KL-as-reward 的主要退化模式。
            "kl_r": _kl_mean,
            "kl_best_ok": _kl_best_ok,
            "kl_w": _kl_w,
            "r_std": float(R.std(dim=1).mean()),
            # E4 的前置统计: 全对组/全错组的占比(全错组多才值得上教师路由)
            "all_right": float((C.min(dim=1).values > 0.5).float().mean()),
            "all_wrong": float((C.max(dim=1).values < 0.5).float().mean()),
            # 232: 决策层"可动组"比例 —— 只有混合组能提供正确性梯度, 这是决策层的硬上限。
            # 实测 gs2 只有 ~6%(all_right 0.93), gs8 应抬到 0.3+, 用这两个量验证"加组"是否真有效。
            "mixed_ratio": float(_mixed.mean()),
            "adv_cov": float((adv.abs() > 1e-9).float().mean()),
        }
        # 提前一期预警"dec 符号翻转": adv_pos 已在 stats 里, 不必新算。
        # fixref 实测 ep2 首采样点 0.918, 第二个就掉到 0.148, 同期 dec 从 +0.04
        # 翻到 -30.8、val 一期掉 55 点 —— 只要盯 adv_pos 就能提前看见。
        # 只在允许负优势进入 dec 的两种 mode 下告警(组内中心化允许负优势是正常语义)。
        if adv_mode in ("fixed_ref", "hybrid_ref") and self.step % 50 == 0:
            _ap = float(stats["adv_pos"])
            if _ap < 0.5:
                self._adv_neg_streak += 1
            else:
                self._adv_neg_streak = 0
            if self._adv_neg_streak >= 3:
                self.log("DISTILL",
                         "[WARN] adv_pos 连续 %d 个采样点 <0.5 (当前 %.4f): "
                         % (self._adv_neg_streak, _ap)
                         + "优势已大面积转负, 最小化 dec 正在压低正确类概率; "
                           "建议 advantage.mode 切 hybrid_ref 或回组内中心化")
        if rw_mode == "ranked":
            # 排到第一的视图本身判对了吗(排序质量, 不是最终精度)
            _ti = rank_score.argmax(dim=1).view(-1, 1)
            stats["top1_acc"] = float(C.gather(1, _ti).mean())

        _rk_cfg = self.cfg["decision"]["ref_kl"]
        beta = float(_rk_cfg["beta"])
        # beta_sched=spars_gate: 压缩深度达标(spars>=spars_on)后才开锚。
        # 依据 V19-V15 逐期差(+0.33/+0.17/-0.29/-0.43/-0.64/-0.82): 锚的价值在"分布回归之后",
        # 不在剪枝最猛时。默认 none -> 与旧版一致。
        if str(_rk_cfg.get("beta_sched", "none") or "none").lower() == "spars_gate":
            _on = float(_rk_cfg.get("spars_on", 0.25) or 0.25)
            _sp = self._sparsity
            if _sp is None or float(_sp) < _on:
                beta = 0.0
        if self.ref_on and self._ref_mode not in ("gap", "sample_w") and beta > 0:
            t = self.pool.primary_hist()
            with torch.no_grad():
                t_logits = _logits(t(X))
            # 复用主前向的 logits(带梯度), 不再为 ref 位单独跑一遍学生前向
            kl = F.kl_div(F.log_softmax(clean_logits, dim=1),
                          F.log_softmax(t_logits, dim=1),
                          log_target=True, reduction="batchmean")
            dec = dec + beta * kl
            stats["ref_kl"] = float(kl.detach())

        # I1 蒸馏课程: 重压缩阶段把 decision 层整体按进度缩放/关掉。
        # 依据: 实测蒸馏峰值都在 spars<=0.06, 崩盘起点在 0.09~0.16, 而无蒸馏的 C0
        # 跑满 0.2991 仍稳 —— 说明后段的蒸馏不是"帮助恢复"而是"持续施压"。
        gate = self._gate_scale()
        if gate != 1.0:
            dec = dec * gate
            stats["gate"] = gate
            stats["gate_spars"] = -1.0 if self._sparsity is None else float(self._sparsity)
        return dec, stats

    def sample_weights(self, X, y, clean_logits):
        """sample_w 口径: 只用教师判断"哪些样本值得继续按原标签压", 不蒸馏分布。

        依据: 训练本身就是监督学习(有真标签), 对教师 logits 再做 KL 是第二个多余目标;
        真正有价值的是教师给出的**样本可信度/重要性**。权重口径:
            w_i = frac_i * (1 - p_s(y_i))^(1/T)
        frac_i = 前 max_teachers 个教师里预测对的占比(教师都对的样本标签更可信);
        1-p_s  = 学生缺口(学生已经会的样本自然归零, 不必额外排程);
        T      = weight_temp, 越大越平滑(T->inf 权重只剩 frac)。
        最后按批次均值归一到 1: 只改样本相对比例, 不改总 loss 尺度。
        """
        if not self.ref_on or self._ref_mode != "sample_w":
            return None, {}
        _rk = self.cfg["decision"]["ref_kl"]
        _T = max(1e-3, float(_rk.get("weight_temp", 1.0) or 1.0))
        _clip = float(_rk.get("w_clip", 0.0) or 0.0)
        _fmin = float(_rk.get("frac_min", 0.0) or 0.0)
        _mt = max(1, int(_rk.get("max_teachers", 3) or 3))
        stats = {}
        _ts = self.pool.all_hist(max_t=_mt)
        if not _ts:
            stats["sw_note"] = 0.0
            return None, stats
        log_ps = F.log_softmax(clean_logits.detach().float(), dim=1)
        with torch.no_grad():
            _tls = [self._teacher_forward(tt, X)[0].float() for _, tt in _ts]
            _votes = torch.stack(
                [(tl.argmax(1) == y).to(log_ps.dtype) for tl in _tls], dim=0)
            frac = _votes.mean(dim=0)
            p_sy = torch.exp(log_ps.gather(1, y.view(-1, 1)).squeeze(1))
            gap = (1.0 - p_sy).clamp(min=0.0, max=1.0)
            _wd = str(_rk.get("weight_dir", "gap") or "gap").lower()
            _base = gap if _wd != "near" else (1.0 - gap)
            w = frac * torch.pow(_base.clamp(min=1e-6), 1.0 / _T)
            # 第三项: 逐样本 KL(教师共识 || 学生) 作"分歧/信息量"输入。
            # ref_kl 不否决, 而是从"独立损失项"降维成"样本筛选的一个特征":
            # 学生错得越远(大 KL)越值得按原标签重压, 但用 k/(k+tau) 饱和,
            # 避免"自信地错"的大 KL 样本独占整批权重。
            _kt = float(_rk.get("kl_temp", 0.0) or 0.0)
            _kg = float(_rk.get("kl_gamma", 0.0) or 0.0)
            if _kt > 0.0 and _kg != 0.0:
                _pl = torch.stack([F.softmax(tl, dim=1) for tl in _tls],
                                  dim=0).mean(0).clamp_min(1e-8)
                kl_i = F.kl_div(log_ps, _pl.log(), log_target=True,
                                reduction="none").sum(dim=1)
                _kf = (kl_i / (kl_i + _kt)).clamp(0.0, 1.0)
                _kc = float(_rk.get("kl_clip", 0.0) or 0.0)
                if _kc > 0.0:
                    _kf = _kf.clamp(max=_kc)
                w = w * torch.pow(_kf.clamp_min(1e-6), _kg)
                stats["sw_kl"] = float(kl_i.mean().detach())
                stats["sw_kfac"] = float(_kf.mean().detach())
                stats["sw_kmx"] = float(kl_i.max().detach())
            if _fmin > 0.0:
                w = w * (frac >= _fmin).to(w.dtype)
            _mean = w.mean()
            if float(_mean.detach()) < 1e-6:
                w = torch.ones_like(w)
                stats["sw_note"] = 1.0   # 权重全零 -> 退化均匀
            else:
                w = w / _mean
                if _clip > 0.0:
                    # 上限必须作用在**归一后**权重上: 归一前裁绝对值等于按批次量级裁,
                    # 同一阈值在 gap 均值 0.05 与 0.5 两个阶段的含义完全不同。
                    _n_clip = int((w > _clip).sum().detach())
                    w = w.clamp(max=_clip)
                    _m2 = w.mean()
                    if float(_m2.detach()) > 1e-6:
                        w = w / _m2
                    stats["sw_wclip_n"] = float(_n_clip)
        stats["sw_wdir"] = 1.0 if str(_rk.get("weight_dir", "gap") or "gap").lower() == "near" else 0.0
        stats["sw_frac"] = float(frac.mean().detach())
        stats["sw_gap"] = float(gap.mean().detach())
        stats["sw_wmean"] = float(w.mean().detach())
        stats["sw_wmax"] = float(w.max().detach())
        stats["sw_wstd"] = float(w.std().detach())
        stats["sw_tcount"] = float(len(_ts))
        stats["sw_temp"] = _T
        return w.detach(), stats

    def _ref_kl_gap(self, X, y, clean_logits):
        """GAP 口径的 ref 位: 独立项 + 教师正确门控的学生缺口权重 + beta 随 spars 退火。

        与 legacy 的三处差别, 都由 11-22 的量纲证据直接指向:
          · 样本权重 w = 1[教师预测对]·(1-p_s(y))。教师错的样本不能放大(等于让学生拟合
            教师的错误分布); 学生会了的样本权重要自然归零, 不必额外排程。
          · beta_eff = beta0·max(0, 1-spars/spars_max)。实测 ref_kl 在 ep1-20->ep31-41
            放大 4.09x 而 beta 恒定, 等于"压缩越深力越大", 与容量反向。
          · 不塞进 dec: 旧实现里 ref_kl 跟着 I1 gate 一起被缩放, 两个缩放互相污染。
        """
        _rk = self.cfg["decision"]["ref_kl"]
        beta0 = float(_rk["beta"])
        _sched = str(_rk.get("beta_sched", "none") or "none").lower()
        _smax = float(_rk.get("spars_max", 0.30) or 0.30)
        _wmode = str(_rk.get("weight_mode", "none") or "none").lower()
        _sp = self._sparsity
        if _sched == "linear_to0" and _sp is not None:
            beta_eff = beta0 * max(0.0, 1.0 - float(_sp) / max(1e-6, _smax))
        elif _sched == "spars_gate":
            _on = float(_rk.get("spars_on", 0.25) or 0.25)
            beta_eff = beta0 if (_sp is not None and float(_sp) >= _on) else 0.0
        else:
            beta_eff = beta0
        stats = {}
        if beta_eff <= 0.0:
            stats["ref_kl"] = 0.0
            stats["ref_beta"] = 0.0
            stats["ref_wfrac"] = 0.0
            return None, stats
        log_ps = F.log_softmax(clean_logits, dim=1)
        _multi = _wmode in ("teacher_frac", "teacher_frac_gap")
        if _multi:
            # 多教师: 取教师池前 max_teachers 个(hist[0] 压缩最少=最可靠),
            # 分布取算术平均作为 KL target, 投票比例作为样本权重
            _mt = max(1, int(_rk.get("max_teachers", 3) or 3))
            _ts = self.pool.all_hist(max_t=_mt)
            with torch.no_grad():
                _tls = [self._teacher_forward(tt, X)[0] for _, tt in _ts]
            _pt = torch.stack([F.softmax(_tl, dim=1) for _tl in _tls]).mean(0)
            log_pt = torch.log(_pt.clamp(min=1e-8))
            t_logits = _tls[0]
        else:
            t = self.pool.primary_hist()
            t_logits, _tf = self._teacher_forward(t, X)
            log_pt = F.log_softmax(t_logits, dim=1)
        # 与 legacy 同向: kl_div(input=log_ps, target=log_pt, log_target=True) = KL(pt||ps)
        kl_i = F.kl_div(log_ps, log_pt, log_target=True,
                        reduction="none").sum(dim=1)
        stats["ref_kl"] = float(kl_i.mean().detach())   # 裸口径, 与旧日志逐项可比
        if _wmode in ("teacher_gap", "teacher_frac", "teacher_frac_gap"):
            with torch.no_grad():
                if _multi:
                    _votes = torch.stack(
                        [(tl.argmax(1) == y).to(kl_i.dtype) for tl in _tls], dim=0)
                    c_t = _votes.mean(dim=0)
                    stats["ref_frac"] = float(c_t.mean().detach())
                    stats["ref_tcount"] = float(len(_tls))
                else:
                    c_t = (t_logits.argmax(1) == y).to(kl_i.dtype)
                    stats["ref_frac"] = float(c_t.mean().detach())
                    stats["ref_tcount"] = 1.0
                p_sy = torch.exp(log_ps.gather(1, y.view(-1, 1)).squeeze(1))
                w = c_t * (1.0 - p_sy).clamp(min=0.0, max=1.0)
                if _multi:
                    _fmin = float(_rk.get("frac_min", 0.0) or 0.0)
                    if _fmin > 0.0:
                        w = w * (c_t >= _fmin).to(w.dtype)
            _ws = w.sum()
            stats["ref_wfrac"] = float(w.mean().detach())
            stats["ref_n"] = float(_ws.detach())
            stats["ref_beta"] = beta_eff
            if float(_ws.detach()) < 1e-6:
                # 整批都没有"教师对且学生不会"的样本 -> 本步 ref 位空转, 记 0 而非 NaN
                stats["ref_kl_w"] = 0.0
                return None, stats
            loss = beta_eff * (w * kl_i).sum() / (_ws + 1e-6)
            stats["ref_kl_w"] = float((w * kl_i).sum().detach() / (_ws + 1e-6))
        else:
            loss = beta_eff * kl_i.mean()
            stats["ref_kl_w"] = stats["ref_kl"]
            stats["ref_wfrac"] = 1.0
            stats["ref_beta"] = beta_eff
        return loss, stats

    # ---- 表征层: 特征蒸馏（chan_kl / attention / mgd / rkd） ----
    def _feature_loss(self, X, ce_ref=None):
        mode = self._feature_mode
        if mode == "chan_kl":
            return self._feature_loss_chan_kl(X)
        return self._feature_loss_v2(X, mode, ce_ref=ce_ref)

    def _s2h_loss(self, X, ce_ref, phase=None):
        """F6: soft(关 fake-quant) -> hard(量化) 的特征一致性。

        两侧用的是**同一份潜在权重**(quant_layers 的 forward 里现算 fake-quant,
        self.weight 存的是全精度潜伏值), 且都在 _bn_eval 下 -> 落差只来自量化;
        剪枝置零的通道两侧都为 0, 不会被当成落差去"补 0"。
        """
        s = self.cfg["feature"].get("s2h") or {}
        names = list(self.cfg["feature"]["taps"])
        soft, hard = {}, {}
        with _bn_eval(self.model):
            taps_s = _TapCapture(self.model, names)
            with torch.no_grad(), quant_bypass(), taps_s:
                _logits(self.model(X))
            soft = dict(taps_s.store)
            taps_h = _TapCapture(self.model, names)
            with taps_h:
                _logits(self.model(X))
            hard = dict(taps_h.store)
        common = [n for n in names if n in soft and n in hard]
        if not common:
            self._warn_once("s2h_no_tap", f"s2h: taps={names} 取不到, 跳过")
            return None, {}
        loss, per, per_raw = None, {}, {}
        for n in common:
            fs = soft[n].detach()
            fh = hard[n]
            if fs.dim() != 4 or fh.dim() != 4:
                continue
            if fs.shape[1] != fh.shape[1]:
                self._warn_once("s2h_ch", f"s2h: {n} 通道 {fs.shape[1]} vs {fh.shape[1]}, 跳过")
                continue
            if fs.shape[-2:] != fh.shape[-2:]:
                fs = F.interpolate(fs, size=fh.shape[-2:], mode="bilinear",
                                   align_corners=False)
            # 逐 tap 相对化: MSE / 教师能量。不相对化时, layer3 特征量级(~1e4)把
            # raw MSE 顶到 1e8, 全局重标定只能给出 scale~1e-11 —— loss 数值仍钉在
            # 目标的 5%, 但**梯度同步被压到 1e-6**, 等于这一项完全空转
            # (22:50 F6 实况: s2h_layer3=2.16e8, s2h_scale=0.0000)。
            _den = float(fs.pow(2).mean().detach())
            term = F.mse_loss(fh, fs) / (torch.as_tensor(_den, device=fs.device) + 1e-6)
            loss = term if loss is None else loss + term
            per[n] = float(term.detach())
            per_raw[n] = float(F.mse_loss(fh, fs).detach())
        if loss is None:
            return None, {}
        st = {f"s2h_{k}": v for k, v in per.items()}
        st.update({f"s2h_{k}_raw": v for k, v in per_raw.items()})
        tr = float(s.get("target_ratio", 0.0) or 0.0)
        if phase == "cooldown":
            # 冷却期结构冻结, 落差只剩量化, 与"自蒸馏锚"高度重叠, 按系数降权。
            tr *= float(s.get("cooldown_scale", 1.0))
        if tr > 0 and ce_ref is not None:
            raw = float(loss.detach())
            scale = min(1000.0, tr * float(ce_ref) / (raw + 1e-8))
            loss = loss * scale
            st["s2h_scale"] = scale
            st["s2h_ratio"] = raw * scale / (float(ce_ref) + 1e-8)
        return loss, st

    def _feature_schedule(self):
        """按全局剪枝比例缩放特征项；返回 [0,1]。"""
        s = (self.cfg["feature"].get("schedule") or {})
        if not s.get("enabled") or self._sparsity is None:
            return 1.0
        if str(s.get("driver", "sparsity")) == "progress":
            prog = self._progress_frac()
            if prog is None:
                self._warn_once("feat_noprog",
                                "feature.schedule.driver=progress 但拿不到总期数 -> 恒 1.0")
                return 1.0
            a = float(s.get("start_progress", 0.0))
            b = float(s.get("end_progress", 0.5))
            if b <= a:
                return 1.0
            t = max(0.0, min(1.0, (prog - a) / (b - a)))
            return t if s.get("mode") == "progressive" else (1.0 - t)
        a = float(s.get("start_sparsity", 0.0))
        b = float(s.get("end_sparsity", 1.0))
        if b <= a:
            return 1.0
        t = max(0.0, min(1.0, (float(self._sparsity) - a) / (b - a)))
        return t if s.get("mode") == "progressive" else (1.0 - t)

    def _pulse_scale(self):
        """F10: 剪枝事件后 N 步的强度脉冲, 返回乘在 target_ratio 上的倍数。

        为什么乘在 target_ratio 而不是乘在 loss 上: target_ratio>0 时 runtime 会把
        特征项整体重标定到 target_ratio*CE, 任何作用在 loss 上的统一倍数(raw 变大)
        都会被 scale 同比例抵消(实测 stage 级 schedule 3.3x 完全无效就是这个原因)。
        只有直接改 target_ratio 才真的改总强度。
        """
        p = ((self.cfg["feature"].get("schedule") or {}).get("pulse") or {})
        if not p.get("enabled") or self._pulse_step is None:
            return 1.0
        peak = float(p.get("peak", 1.5))
        steps = int(p.get("steps", 100))
        if steps <= 0 or peak <= 1.0:
            return 1.0
        left = steps - (self.step - self._pulse_step)
        if left <= 0:
            return 1.0
        return 1.0 + (peak - 1.0) * (left / float(steps))

    @staticmethod
    def _cka(fs, ft):
        """linear CKA；对通道数不同也成立。空间不一致时先把教师插值到学生尺寸。"""
        if fs.dim() != 4 or ft.dim() != 4:
            return 0.0
        if fs.shape[-2:] != ft.shape[-2:]:
            ft = F.interpolate(ft, size=fs.shape[-2:], mode="bilinear",
                               align_corners=False)
        xs = fs.permute(0, 2, 3, 1).reshape(-1, fs.shape[1]).float()
        xt = ft.permute(0, 2, 3, 1).reshape(-1, ft.shape[1]).float()
        xs = xs - xs.mean(dim=0, keepdim=True)
        xt = xt - xt.mean(dim=0, keepdim=True)
        gx = xs.t() @ xs
        gt = xt.t() @ xt
        cross = xt.t() @ xs
        denom = gx.norm() * gt.norm()
        return float((cross.norm() ** 2 / (denom + 1e-8)).clamp(0.0, 1.0))

    def _teacher_forward(self, t, X):
        """步内复用教师前向: 同一 step 同一教师同一输入只跑一遍。

        一个 joint step 里教师会被三处独立调用(_decision_loss 的 soft_distill、
        _ref_kl_gap 的多教师投票、_feature_loss_v2 的逐教师 tap), 各自跑一遍完整
        前向; N=3 教师时实测每步 7 遍 x B。这里合并成 1 遍/教师, logits 与特征 tap
        一次取全, 省 4 遍。

        等价性: 教师构造时已 .eval(), 所以 _bn_eval(t) 对它是空操作;
        三处共用同一份 (logits, taps) 与各自跑一遍逐位一致。
        GETA_TFWD_CACHE=0 退回旧行为(不共享), 用于 A/B。
        """
        names = []
        if self.feature_on:
            names = list(self.cfg["feature"].get("taps") or [])
        _cached = (os.environ.get("GETA_TFWD_CACHE", "1") != "0")
        if _cached:
            # 必须按 self.step 门控: 跨步不清会因不同 batch 复用同一 data_ptr 而误命中
            if getattr(self, "_tfwd_step", None) != self.step:
                self._tfwd_cache = {}
                self._tfwd_step = self.step
            c = self._tfwd_cache
            key = (id(t), X.data_ptr())
            if c is not None:
                hit = c.get(key)
                if hit is not None:
                    return hit
        cap = _TapCapture(t, names) if names else None
        with torch.no_grad(), _bn_eval(t):
            if cap is not None:
                with cap:
                    lg = _logits(t(X))
                feats = dict(cap.store)
            else:
                lg = _logits(t(X))
                feats = {}
        out = (lg.detach(), feats)
        if _cached:
            if getattr(self, "_tfwd_cache", None) is None:
                self._tfwd_cache = {}
            self._tfwd_cache[key] = out
        return out

    def _log_dispute(self, tap, rel, ws):
        """dispute 模式的诊断行: 分歧度 + 最终权重, 每 100 步打一次。"""
        if int(self.step) % 100 != 0:
            return
        try:
            print(f"[W-DISP] step={int(self.step)} tap={tap} "
                  f"disp={['%.4f' % float(x) for x in rel]} "
                  f"w={['%.3f' % float(x) for x in ws]}", flush=True)
        except Exception:
            pass

    def _teacher_weights(self, scores, eps):
        """CKA -> softmax -> floor -> 归一化。任何合法教师都不置零。"""
        n = len(scores)
        if n <= 1:
            return [1.0]
        floor = min(self._tw_floor, 0.99 / n)
        if self._tw_mode == "uniform":
            base = [1.0 / n] * n
        else:
            s = torch.tensor(scores, dtype=torch.float32, device=self.device)
            base = F.softmax(s / self._tw_tau, dim=0).tolist()
        # 先给每个教师 floor, 再把剩余质量按 softmax 分配; 这样归一化后
        # 仍保证 w_i >= floor, 不会被归一化压到 floor 以下。
        w = [floor + (1.0 - n * floor) * float(x) for x in base]
        total = sum(w)
        return [x / total for x in w]

    def _tw_score(self, ep, fs, ft):
        """按 every_steps 更新 CKA 的 EMA; 其它 step 复用缓存。"""
        if self.step % self._tw_every == 0 or ep not in self._tw_cache:
            raw = self._cka(fs, ft)
            prev = self._tw_ema_scores.get(ep)
            if prev is None:
                cur = raw
            else:
                cur = self._tw_ema * prev + (1.0 - self._tw_ema) * raw
            self._tw_ema_scores[ep] = cur
            self._tw_cache = dict(self._tw_ema_scores)
        return float(self._tw_cache.get(ep, 0.0))

    def _feature_loss_v2(self, X, mode, ce_ref=None):
        """attention / mgd / rkd 的共用前向与逐层分支。"""
        f = self.cfg["feature"]
        names = list(f["taps"])
        taps_s = _TapCapture(self.model, names)
        with _bn_eval(self.model), taps_s:
            _logits(self.model(X))
        feats_s = dict(taps_s.store)

        # 单教师 = 历史行为; 多教师 = teacher_weight.enabled。
        if self._tw_on and self.pool.hist:
            teachers = list(self.pool.hist)
        else:
            teachers = [(None, self.pool.primary_hist())]
        teacher_feats = []
        for ep, t in teachers:
            _tlg, _tft = self._teacher_forward(t, X)
            teacher_feats.append((ep, _tft))

        common = [n for n in names
                  if n in feats_s and all(n in ft for _, ft in teacher_feats)]
        if not common:
            self._warn_once("no_tap", f"taps={names} 在模型与教师上取不到, 特征层跳过")
            return None, {}

        sched = self._feature_schedule()
        loss = None
        per = {}
        for n in common:
            fs = feats_s[n]
            if fs.dim() != 4:
                self._warn_once(f"bad_dim_{n}",
                                f"tap '{n}' 维度 {tuple(fs.shape)} 不是 4D, 当前 {mode} 跳过")
                continue
            scores, terms, losses_by_ep = [], [], {}
            fts = []
            for ep, feats_t in teacher_feats:
                ft = feats_t[n].detach()
                if ft.dim() != 4:
                    continue
                if mode == "attention":
                    term = self._attention_loss(fs, ft, f["attention"])
                elif mode == "mgd":
                    term = self._mgd_loss(n, fs, ft, f["mgd"],
                                          key_suffix=str(ep),
                                          role=self._mgd_role(ep))
                elif mode == "rkd":
                    term = self._rkd_loss(fs, ft, f["rkd"])
                else:
                    raise RuntimeError(f"未知 feature.mode={mode!r}")
                if term is None:
                    continue
                scores.append(self._tw_score(ep, fs.detach(), ft)
                              if self._tw_on else 0.0)
                terms.append(term)
                fts.append(ft)
                losses_by_ep[ep] = float(term.detach())
            if not terms:
                continue
            ws = self._teacher_weights(scores, [ep for ep, _ in teacher_feats])
            # dispute: 基础权重再乘"偏离共识"的惩罚 —— 教师之间吵的 tap 不该等权,
            # 让靠近共识的教师主导(多教师的价值是不确定性, 不是更多同权目标)。
            if self._tw_on and self._tw_mode == "dispute" and len(terms) > 1:
                _tau = max(1e-6, float((f.get("teacher_weight") or {}).get("disp_tau", 1.0) or 1.0))
                _cons = sum(w * ft for w, ft in zip(ws, fts))
                _scale = _cons.flatten(1).norm(dim=1).mean().clamp_min(1e-6)
                _rel = torch.stack([(ft - _cons).flatten(1).norm(dim=1).mean() for ft in fts]) / _scale
                _p = F.softmax(-_rel / _tau, dim=0)
                ws = [a * float(b) for a, b in zip(ws, _p)]
                _s = sum(ws)
                if _s > 0:
                    ws = [a / _s for a in ws]
                self._log_dispute(n, _rel.detach().tolist(), ws)
            weighted = sum(w * term for w, term in zip(ws, terms))
            tw = self._tap_weight(n, f["budget"])
            weighted = f["alpha"] * tw * sched * weighted
            # 逐 tap 量级归一化: 各 tap 原始量级差 30 倍以上时, 后者会被全局
            # target_ratio 按量级独占, 等于只蒸浅层。除以自己的 EMA 量级后每个 tap 贡献相当。
            tn = f.get("tap_norm") or {}
            if tn.get("enabled", False):
                _ema = float(tn.get("ema", 0.9))
                _cur = float(weighted.detach())
                _prev = self._tap_ema.get(n)
                _ref = _cur if _prev is None else _ema * _prev + (1.0 - _ema) * _cur
                self._tap_ema[n] = _ref
                _init = self._tap_ema_init.setdefault(n, _cur)
                # ref_floor: 分母不低于首值的 ref_floor 倍。否则 tap 表示一塌, 分母跟着塌,
                # 归一化值被动放大, 该 tap 反过来抢整块预算并把坍缩锁死(自激发)。
                _floor = float(tn.get("ref_floor", 0.0) or 0.0)
                if _floor > 0 and _init > 0:
                    _ref = max(_ref, _floor * _init)
                weighted = weighted / (_ref + 1e-8)
                # 除以自身 EMA 是正反馈: 表示一坍缩 -> 原始量级变小 -> 归一化值反而变大
                # -> 更强的梯度 -> 继续坍缩(block 臂 ep9 的 feat_layer3.0=0.1777 即是此路)。
                # clamp_max 给归一化值加上限, 0=关闭(保持历史行为)。
                _cap = float(tn.get("clamp_max", 0.0) or 0.0)
                if _cap > 0:
                    weighted = torch.clamp(weighted, max=_cap)
            loss = weighted if loss is None else loss + weighted
            per[n] = float(weighted.detach())
            for (ep, _), cka, w in zip(teacher_feats, scores, ws):
                self._record_tw(ep, cka, w, {n: losses_by_ep.get(ep, 0.0)})

        fstats = {f"feat_{k}": v for k, v in per.items()}
        # 强度脉冲(F10)只能改 target_ratio 本身: 乘在 loss 上会被下面的 scale 抵消。
        pulse = self._pulse_scale()
        tr = float(f.get("target_ratio", 0.0) or 0.0) * pulse
        if tr > 0 and ce_ref is not None and loss is not None:
            raw = float(loss.detach())
            # collapse_guard(默认 0 = 关): 某个 tap 的原始量级骤降时, 整步特征项直接跳过。
            # 依据 blockfix ep31: 某 tap 由 ~0.9 掉到 0.0004 -> 总 raw 坍缩 -> want 由
            # 0.0050 跳到 0.1122(22 倍) -> 同一步权重爆掉(ep32 DIAG w_rel=50247、max=3.8e6)
            # -> train acc 0.7548 单期掉到 0.2468, 之后 20 期才爬回 0.79。
            # 跳一步的代价远小于权重爆炸, 且 EMA 只在正常步更新, 不会跟着坍缩值下移。
            _sg = f.get("scale_guard") or {}
            _cg = float(_sg.get("collapse_ratio", 0.0) or 0.0)
            _xg = float(_sg.get("explode_ratio", 0.0) or 0.0)
            # 双边 guard(默认 0/0 = 关, 关闭时零开销):
            # collapse 侧依据 blockfix ep31(单 tap 0.9->0.0004 -> want 涨 22 倍 -> w_rel 50247);
            # explode 侧依据 ema 臂 ep2-4 与 s2h ep5: 教师/辅助项原始距离暴涨 3~7 个数量级
            # (ema feat_layer3 0.14->5418、s2h_layer3_raw 0.086->87773), 闭环把倍率压到 1e-4 级,
            # 特征项等于静默关闭; s2h 那次还伴随 w_rel max=10.3、layer3 rel 0.958 -> val 0.8486->0.5685。
            if _cg > 0 or _xg > 0:
                _ema = self._feat_raw_ema
                _rec = int(_sg.get("explode_recover_steps", 0) or 0)
                _bad = 0
                if _ema is not None:
                    if _cg > 0 and raw < _cg * _ema:
                        _bad = -1
                    elif _xg > 0 and raw > _xg * _ema:
                        _bad = 1
                if _bad != 0:
                    self._feat_skip_streak += 1
                    # 连续跳过过多说明不是异常而是新稳态(教师口径换了/压缩阶段推进),
                    # 此时重置 EMA 并接受新量级, 否则特征项会被永久关掉。
                    if _rec > 0 and self._feat_skip_streak >= _rec:
                        self._feat_raw_ema = raw
                        self._feat_skip_streak = 0
                        self._warn_once("feat_recover",
                                        "连续 %d 步特征项量级异常, 重置 EMA=%.4f 并恢复"
                                        % (_rec, raw))
                    else:
                        self._warn_once("feat_collapse" if _bad < 0 else "feat_explode",
                                        "特征项原始量级%s(raw=%.4f vs EMA=%.4f), 跳过该步"
                                        % ("骤降" if _bad < 0 else "暴涨", raw, _ema))
                        fstats["feat_skip"] = 1.0
                        fstats["feat_raw"] = raw
                        return loss * 0.0, fstats
                else:
                    self._feat_skip_streak = 0
                self._feat_raw_ema = raw if _ema is None else (0.9 * _ema + 0.1 * raw)
            want = min(1000.0, tr * float(ce_ref) / (raw + 1e-8))
            # 静默崩取证: 12-01 的 S 臂在 ep13 一步内 raw≈0 -> want 涨 2e4 倍, 全程无告警。
            _pw = self._feat_want_prev
            if _pw and _pw > 0:
                _wr = want / _pw
                if _wr > 10.0 or _wr < 0.1:
                    self._warn_once("feat_want_jump",
                                    "特征项目标倍率突变 %.3g -> %.3g (%.0fx), raw=%.3g; "
                                    "单步内特征量级坍塌/暴涨, 若随后 val 骤降请查 tap 与剪枝步"
                                    % (_pw, want, _wr, raw))
            self._feat_want_prev = want
            # scale_guard: 期内固定倍率(每期首步定锚), 跨期增长不超过 max_growth 倍。
            # 不限速时, 任一 tap 坍缩 -> 总原始量级骤降 -> 倍率在期内暴涨 20 倍以上,
            # 剩下的 tap 被超额放大 -> 过冲 -> 再坍缩(block 臂 ep9 的 0.0015 -> 0.0346)。
            _mg = float((f.get("scale_guard") or {}).get("max_growth", 0.0) or 0.0)
            if _mg > 0:
                # track: epoch(默认, 期内冻结锚点) / step(期内也跟 want, 跨期增长仍受
                # max_growth 约束)。冻结锚点的代价: raw 在期内衰减 2~4 倍时 want 同步
                # 变大而 scale 不动, 实际 feat_ratio 从期首 0.1000 掉到 0.03 量级。
                # 实测 abl_sp04_teachercka_mgd_bit8_blockfix(9 tap, max_growth=2.0):
                # feat_ratio 均值 0.0495、最低 0.0045、75% 的采样点 < 0.08。
                _track = str(((f.get("scale_guard") or {}).get("track", "epoch")
                              or "epoch")).lower()
                _prev_s = self._feat_scale_prev
                if _track == "step":
                    _ref_s = want if _prev_s is None else _prev_s
                    scale = min(max(want, _ref_s / _mg), _ref_s * _mg)
                    self._feat_scale_anchor = scale
                else:
                    if self._feat_scale_anchor is None:
                        self._feat_scale_anchor = (want if _prev_s is None
                                                   else min(max(want, _prev_s / _mg),
                                                            _prev_s * _mg))
                        if pulse != 1.0:
                            self._warn_once("scale_guard+pulse",
                                            "scale_guard 开启时 pulse 会被期首锚点吸收, pulse 实际失效")
                    scale = self._feat_scale_anchor
                fstats["feat_scale_want"] = want
            else:
                scale = want
            loss = loss * scale
            fstats["feat_scale"] = scale
            fstats["feat_ratio"] = raw * scale / (float(ce_ref) + 1e-8)
            if pulse != 1.0:
                fstats["feat_pulse"] = pulse
        return loss, fstats

    def _attention_loss(self, fs, ft, cfg):
        """空间 attention：通道维聚合 -> 每样本归一化 -> MSE。"""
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
            return F.smooth_l1_loss(ms, mt)
        return F.mse_loss(ms, mt)

    def _mgd_role(self, ep):
        """教师的角色名, 用作 generator 的稳定 key(dense 不变, nearest/random 每期换)。"""
        if ep is None:
            return "solo"
        try:
            return str(self._teacher_type(ep))
        except Exception:
            return "hist"

    @staticmethod
    def _mgd_mse(pred, target, loss):
        """MGD 的重建误差。partial = 只罚"学生响应低于教师"的通道。

        用 mse 时被剪死的通道(学生恒 0、教师有值)会被持续惩罚, 等于在惩罚剪枝本身;
        partial 只保留 max(0, t - s) 的部分, 剪枝造成的 0 响应不再产生梯度。
        """
        if loss == "partial":
            return F.mse_loss(torch.clamp(target - pred, min=0.0),
                              torch.zeros_like(target))
        if loss == "cosine":
            # 有界度量: 1 - cos ∈ [0,2], 分母是两侧自身的范数, 表示塌缩时
            # 只饱和(→1)而不会像 MSE 那样把 raw 甩到 1e3~1e4 再把倍率压成 0。
            # 代价: 丢掉幅值信息(量化改的正是幅值), 所以只作为"止崩"档, 不作为主判据。
            return (1.0 - F.cosine_similarity(pred, target, dim=1)).mean()
        return F.mse_loss(pred, target)

    def _tap_alive_mask(self, name, c, ref):
        """tap 输出的存活通道(1) / 已剪通道(0), 形状 [1,C,1,1], dtype 同 ref。

        依据: DACO commit 把整组通道的 conv 权重置零, 而 fake-quant 不改变 0,
        所以 ||W_c||==0 就等于"该通道已死" —— 不必把 group mask 跨模块传进来。
        stage 级 tap(如 layer3)取该 stage 最后一个 block 的 conv2。
        """
        mods = dict(self.model.named_modules())
        cand = mods.get(f"{name}.conv2")
        if cand is None:
            subs = [n for n in mods
                    if n.startswith(name + ".") and n.endswith(".conv2")]
            if subs:
                cand = mods[sorted(subs)[-1]]
        if cand is None or not hasattr(cand, "weight"):
            return None
        w = cand.weight.detach()
        if w.dim() != 4 or int(w.shape[0]) != int(c):
            return None
        alive = (w.reshape(w.shape[0], -1).abs().sum(1) > 0).to(ref.dtype)
        return alive.view(1, -1, 1, 1)

    def _mgd_loss(self, name, fs, ft, cfg, key_suffix="", role=None):
        """MGD：遮住学生特征，用训练期 generator 重建教师完整特征。"""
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
        suffix = str(key_suffix) if persist == "epoch" else str(role or key_suffix)
        key = (name, c, tc, fs.shape[-2], fs.shape[-1], fs.device, suffix)
        gen = self._mgd_gens.get(key)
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
            self._mgd_gens[key] = gen
            self._mgd_opts[key] = torch.optim.Adam(gen.parameters(), lr=float(cfg["lr"]))
            self.log("DISTILL", f"MGD generator 初始化: {name} C={c}->{tc} "
                                f"HxW={tuple(fs.shape[-2:])} key={suffix} "
                                f"loss={loss_type} persist={persist}")
        if not hasattr(self, "_mgd_dom_warn"):
            self._mgd_dom_warn = set()
        ratio = float(cfg["mask_ratio"])
        # domain=alive: 只在"存活通道域"内采样遮挡并计算损失。被剪死的通道在学生侧
        # 恒为 0, 教师侧因 BN 仿射并不为 0, 全图 mse 因此持续惩罚剪枝本身(见
        # _mgd_mse docstring); partial 想免罚但 clamp(t-s,0) 对死通道恒正, 落空。
        # alive 由 tap 对应 conv2 的权重范数反推, 教师特征同域置零, 分母取存活元素数。
        # full=历史口径, 行为不变。
        _dom = str(cfg.get("domain", "full") or "full").lower()
        alive = None
        if _dom == "alive":
            alive = self._tap_alive_mask(name, c, fs)
            if alive is None and (name, suffix) not in self._mgd_dom_warn:
                self._mgd_dom_warn.add((name, suffix))
                self.log("DISTILL", f"domain=alive 但 {name} 取不到存活掩码, 退回 full")
        mask_mode = str(cfg.get("mask_mode", "random") or "random").lower()
        if mask_mode == "pruned":
            # F8: 把"被剪掉的通道"整组置零, 不足部分随机补足到 ratio。
            # 剪枝通道的 conv 权重恒为 0(commit 后置零, 量化不改变 0), 所以不用把
            # DACO 的 group mask 跨模块传进来 —— 直接从 tap 对应 conv2 的权重反推。
            alive = self._tap_alive_mask(name, c, fs)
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
        opt = self._mgd_opts[key]
        opt.zero_grad(set_to_none=True)
        g_loss.backward()
        opt.step()
        rec = gen(fs * mask)
        if _den > 0 and (name, suffix) not in getattr(self, "_mgd_dom_dbg", set()):
            if not hasattr(self, "_mgd_dom_dbg"):
                self._mgd_dom_dbg = set()
            self._mgd_dom_dbg.add((name, suffix))
            _num = float((((rec - ft_d) ** 2) * alive_t).sum())
            self.log("DISTILL",
                     f"domain=alive {name} alive_ratio={float(alive.mean()):.3f} "
                     f"den={_den:.1f} num={_num:.3f} "
                     f"out={_num / max(_den, 1.0):.5f} "
                     f"fs_absmean={float(fs.abs().mean()):.4f} "
                     f"ft_absmean={float(ft.abs().mean()):.4f}")
        if _den > 0 and loss_type == "mse":
            out = (((rec - ft_d) ** 2) * alive_t).sum() / max(_den, 1.0)
        else:
            out = self._mgd_mse(rec, ft_d, loss_type)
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
                cnt = self._mgd_zero.get(zk, 0) + 1
                self._mgd_zero[zk] = cnt
                if cnt == 50:
                    self.log("DISTILL",
                             f"MGD partial 在学生项连续 50 步为 0 ({name}): "
                             "重建值整体高于教师, 特征项空转, 本臂不能按'有效'记")
            else:
                self._mgd_zero[zk] = 0
        return out

    def _rkd_loss(self, fs, ft, cfg):
        """RKD：只匹配样本间距离/角度，天然不要求通道数一致。"""
        b = fs.shape[0]
        if b < 2:
            self._warn_once("rkd_b1", "RKD 需要 batch>=2，当前跳过")
            return None
        vs = fs.flatten(1)
        vt = ft.flatten(1)
        vs = F.normalize(vs, dim=1)
        vt = F.normalize(vt, dim=1)
        if cfg.get("distance") == "angle":
            ss = vs @ vs.t()
            tt = vt @ vt.t()
            return F.smooth_l1_loss(ss, tt.detach())
        ds = torch.cdist(vs, vs)
        dt = torch.cdist(vt, vt)
        # 用 batch 内平均距离归一化，消除教师/学生特征尺度差。
        ds = ds / (ds.mean() + 1e-8)
        dt = dt / (dt.mean() + 1e-8)
        return F.smooth_l1_loss(ds, dt.detach())

    def _feature_loss_chan_kl(self, X):
        f = self.cfg["feature"]
        names = list(f["taps"])
        taps_s = _TapCapture(self.model, names)
        with _bn_eval(self.model), taps_s:
            _logits(self.model(X))              # 这一条前向为了拿中间层, 图必须保留
        feats_s = dict(taps_s.store)

        t = self.pool.primary_hist()
        # 教师侧也锁 BN: 否则学生用 running stats、教师用 batch stats(KL 会凭空变大)。
        # 正常情况教师已 eval, 这层保护对影子教师(与学生同结构)才有实际作用。
        # 与 decision/ref 共用同一份前向(见 _teacher_forward), 同 step 同输入只跑一遍。
        _tlg, feats_t = self._teacher_forward(t, X)

        common = [n for n in names if n in feats_s and n in feats_t]
        if not common:
            self._warn_once("no_tap", f"taps={names} 在模型与教师上取不到, 特征层跳过")
            return None, {}

        loss = None
        per = {}
        kept = []          # [(name, 逐通道分布)], 用来查重
        for n in common:
            ps = self._chan_dist(feats_s[n])
            # P0: 去重 tap。resnet20 是 layer3 -> avg_pool2d(8,8) -> linear, 而
            # _chan_dist 对 4D 特征按空间均值降到逐通道分布, 于是
            # avg_pool 的 tap 恰好等于 layer3 的空间均值(实测两者 KL 完全相同
            # 0.1020/0.1020、0.0960/0.0960), 等于 layer3 被 alpha 计了两次。
            dup = None
            for m, ps_m in kept:
                if ps.shape == ps_m.shape and torch.allclose(
                        ps.detach(), ps_m.detach(), atol=1e-6, rtol=1e-4):
                    dup = m
                    break
            if dup is not None:
                self._warn_once(f"dup_{n}",
                                f"tap '{n}' 与 '{dup}' 的逐通道分布完全相同, 已去重"
                                f"(否则同一个量被 alpha 计两次); 建议从 feature.taps 删掉一个")
                continue
            kept.append((n, ps))
            with torch.no_grad():
                pt = self._chan_dist(feats_t[n])
            if f["divergence"] == "forward":
                kl = F.kl_div(torch.log(ps + 1e-8), pt, reduction="batchmean")
            else:
                kl = F.kl_div(torch.log(pt + 1e-8), ps, reduction="batchmean")
            w = self._tap_weight(n, f["budget"])
            term = f["alpha"] * w * kl
            loss = term if loss is None else loss + term
            per[n] = float(kl.detach())
        return loss, {f"feat_{k}": v for k, v in per.items()}

    @staticmethod
    def _chan_dist(feat):
        """[B,C,H,W] -> 每样本逐通道分布的 logits([B,C]); 已池化时原样返回。"""
        if feat.dim() == 4:
            feat = feat.mean(dim=(2, 3))
        return F.softmax(feat, dim=1)

    def _tap_weight(self, name, budget):
        if budget == "uniform":
            return 1.0
        # sensitivity: 浅层权重更低(与"越靠后语义越强"的先验一致);
        # 真正的敏感度要用 E3 的逐层梯度范数来定, 这里是占位定义。
        # block 级 tap("layer2.1") 按所属 stage 取先验, 与 stage 级同口径。
        order = {n: i for i, n in enumerate(["layer1", "layer2", "layer3", "layer4", "avg_pool"])}
        stage = name.split(".")[0]
        return 0.5 ** order.get(stage, order.get(name, 0))

    # ================= 参数层: 投影 =================
    def _roll_weight_anchor(self):
        """W1: 只在"压缩结构真的变了"时滚球心(commit), 不是每期都滚。

        每期都滚等于把约束退化成"期内不许漂" —— 跨期累积无界, 在 cooldown
        (无 commit、lr 仍在余弦尾段) 尤其错: 球心跟着权重跑, 约束等于不存在。
        按 commit 滚, cooldown 段球心冻结, ||w-a||<=eps 才真的限住累积漂移。
        """
        _q_keys = ("d_quant", "t_quant", "q_m")
        with torch.no_grad():
            self.anchor = {n: p.detach().clone()
                           for n, p in self.model.named_parameters() if p.numel() > 0}
            self._pairs = [(p, self.anchor[n]) for n, p in self.model.named_parameters()
                           if n in self.anchor and p.numel() > 0
                           and not any(k in n for k in _q_keys)]
            self._anchor_norm_t = torch.stack([a.norm() for _, a in self._pairs])
            self._anchor_nnz_t = torch.stack(
                [torch.count_nonzero(a).double() for _, a in self._pairs])
        self.log("DISTILL", f"W1 球心随 commit 重置: 张量={len(self._pairs)} "
                            f"dev_prev={self._w_dev_prev}")

    # ---- 谱几何投影(S1/S2/S3), 全部 no_grad, 只在 project_weights 里调 ----
    @staticmethod
    def _as2d(t):
        """conv 权重 [out,in,k,k] -> [out, in*k]; BN/偏置保持原样。"""
        return t.reshape(t.shape[0], -1) if t.dim() > 2 else t

    def _spec_sigma_max(self, m):
        """σ_max(幂迭代): 只用到 3~6 次 matmul, 比 SVD 便宜得多。m 为 2D float32。"""
        if m.numel() == 0:
            return m.new_zeros(())
        x = torch.ones(m.shape[1], dtype=m.dtype, device=m.device)
        x = x / x.norm().clamp_min(1e-12)
        for _ in range(self._spec_iters):
            y = m.t() @ (m @ x)
            x = y / y.norm().clamp_min(1e-12)
        return (m @ x).norm()

    def _spec_basis(self, key, a2):
        """锚点 a2 的 SVD 基 (U, S, V, r_keep); commit 时整体刷新。"""
        ent = self._spec_cache.get(key)
        if ent is not None and not self._spec_refresh:
            return ent
        U, S, Vh = torch.linalg.svd(a2, full_matrices=False)
        V = Vh.transpose(0, 1).contiguous()
        if self._spec_rank_ratio >= 1.0:
            r_keep = int(S.numel())
        else:
            _c = torch.cumsum(S * S, 0)
            r_keep = int((_c < self._spec_rank_ratio * _c[-1].clamp_min(1e-12)).sum().item()) + 1
            r_keep = min(max(r_keep, 1), int(S.numel()))
        ent = (U, S, V, r_keep)
        self._spec_cache[key] = ent
        return ent

    def _spec_project_masked(self, p, w2, a2, keep, eps, eps_floor):
        """剪枝层的"掩码内投影": 只在存活行子矩阵上约束, 零行原样保留。

        keep 是 w2 的行存活掩码(剪枝把整行输出通道置零)。锚的受限谱 A_s 与
        全谱不同(n_sub << r_full), 必须各自算基; 基按 (id(p), n_sub) 缓存在
        _spec_cache, commit 时随 _spec_refresh 整体失效。
        """
        Ws = w2[keep]
        As = a2[keep]
        if min(As.shape) < self._spec_min_dim:
            return False, False
        if not torch.isfinite(Ws).all():
            return False, False
        d = Ws - As
        mode = self._spec_mode
        touched = False
        viol = False
        if mode in ("radius", "none"):
            lim = eps * float(As.norm().item())
            if eps_floor > 0.0:
                lim = max(lim, eps_floor)
            dn = float(d.norm().item())
            if dn > lim:
                out_s = As + d * (lim / dn)
                touched = viol = True
            else:
                return False, False
        else:
            U, S, V, r_keep = self._spec_basis((id(p), "m", int(As.shape[0])), As)
            D = U.t() @ d @ V
            removed = 0.0
            if mode == "subspace":
                removed = float(D[:, r_keep:].norm().item())
                D = torch.cat([D[:, :r_keep], torch.zeros_like(D[:, r_keep:])], dim=1)
            lim = eps * S
            if eps_floor > 0.0:
                lim = lim.clamp(min=eps_floor)
            if mode == "order":
                _rr = float(max(1, min(As.shape)))
                lim = torch.full_like(S, eps * float(As.norm().item()) / (_rr ** 0.5))
                if eps_floor > 0.0:
                    lim = lim.clamp(min=eps_floor)
            coln = D.norm(dim=0)
            over = coln > lim
            if bool(over.any()):
                D = D * torch.clamp(lim / coln.clamp_min(1e-12), max=1.0).unsqueeze(0)
                touched = viol = True
            if removed > 0.0:
                touched = True
                _budget = float(eps * S.norm().item())
                viol = viol or removed > max(_budget, 1e-12)
            if not touched:
                return False, False
            out_s = As + U @ D @ V.t()
        out = w2.clone()
        out[keep] = out_s
        p.data.copy_(out.reshape(p.shape).to(p.data.dtype))
        return viol, True

    def _spec_project_one(self, p, a, eps, eps_floor):
        """就地对单张量做谱几何投影。返回 (是否越界, 是否改动)。"""
        if p.dim() < 2:
            return False, False
        w2 = self._as2d(p.data).float()
        a2 = self._as2d(a).float()
        if w2.shape != a2.shape or min(w2.shape) < self._spec_min_dim:
            return False, False
        # 非有限值一律不碰: 一旦把 NaN 写回 p.data, 整模型会在下一步全面 NaN
        # (谱路径的钳制因子会把 NaN 乘到每一份位移上)。
        if not torch.isfinite(w2).all():
            return False, False
        if self._spec_mask_inner:
            _keep = (w2 != 0).any(dim=1)
            _nk = int(_keep.sum())
            if _nk == 0:
                return False, False
            if _nk < int(w2.shape[0]):
                return self._spec_project_masked(p, w2, a2, _keep, eps, eps_floor)
        if self._spec_mode == "radius":
            d2 = w2 - a2
            if not (torch.isfinite(w2).all() and torch.isfinite(d2).all()):
                return False, False
            sa = float(self._spec_sigma_max(a2).item())
            if not (sa > 0.0) or sa != sa:
                return False, False
            sd = float(self._spec_sigma_max(d2).item())
            if sd != sd:
                return False, False
            # 预算口径必须与 Frobenius 球对齐, 否则"同 ε"下强度差 √r 倍:
            #   ellipsoid 的 lim_j=ε·σ_j 恰好对应 ‖Δ‖_F ≤ ε‖a‖_F(逐方向各占 σ_j 的 ε);
            #   radius 若直接 lim=ε·σ_max, 最坏 ‖Δ‖_F 可达 √r·ε‖a‖_F(r≈min(out,in*k)),
            #   实测 ep4 时 w_dev_max 已 1.45(位移超过球心范数本身) -> 训崩到 NaN。
            # 取 ε·‖a‖_F/√r 作为单一方向的上限: 同样"总能量预算", 但集中在一个方向。
            r_eff = float(max(1, min(w2.shape)))
            lim = eps * float(a2.norm().item()) / (r_eff ** 0.5)
            if eps_floor > 0:
                lim = max(lim, eps_floor)
            if sd <= lim:
                return False, False
            out = a2 + d2 * (lim / sd)
        else:
            U, S, V, r_keep = self._spec_basis(id(p), a2)
            D = U.t() @ (w2 - a2) @ V                 # r×r, 第 j 列=沿 v_j 的位移
            removed = 0.0
            if self._spec_mode == "subspace":
                # 只允许前 r_keep 个奇异方向动: 其余分量直接丢
                removed = float(D[:, r_keep:].norm().item())
                D = torch.cat([D[:, :r_keep], torch.zeros_like(D[:, r_keep:])], dim=1)
            lim = eps * S
            if eps_floor > 0:
                lim = lim.clamp(min=eps_floor)
            if self._spec_mode == "order":
                # 谱序守恒: 逐方向预算取同一个绝对值(不乘 σ_j), 只保留"总能量"这一份约束。
                # 这样主方向不能再膨胀(它的预算和零空间一样大), 谱形状 σ_i/σ_1 被钉住;
                # 与 ellipsoid 的 ε·σ_j 相比, 差别只在于"允不允许主方向按比例扩张"。
                _r = float(max(1, min(w2.shape)))
                lim = torch.full_like(S, eps * float(a2.norm().item()) / (_r ** 0.5))
                if eps_floor > 0:
                    lim = lim.clamp(min=eps_floor)
            coln = D.norm(dim=0)
            over_cols = coln > lim
            touched = bool(over_cols.any()) or removed > 0.0
            if not touched:
                return False, False
            if bool(over_cols.any()):
                D = D * torch.clamp(lim / coln.clamp_min(1e-12), max=1.0).unsqueeze(0)
            out = a2 + U @ D @ V.t()
        p.data.copy_(out.reshape(p.shape).to(p.data.dtype))
        # S3 的"越界"另给判据: 被丢掉的分量是否超过整份预算
        _viol = True
        if self._spec_mode == "subspace" and removed > 0.0:
            _budget = float(eps * S.norm().item())
            _viol = removed > max(_budget, 1e-12)
        return _viol, True

    def project_weights(self, progress=1.0):
        """post-step ε-球投影: ||w - w_anchor|| <= ε * ||w_anchor||。

        注意: 剪枝仍在进行时, 被剪通道会从 0 变 0、未剪通道会漂移, 投影与剪枝
        会互相拉扯。所以这里只投影"存活且非零"的参数, 并把越界量打出来观察。
        """
        if not self.cfg["weight"]["enabled"] or not self.anchor:
            return {}
        # W3 软球 / W4 量化球: 约束由 extra_loss 的惩罚项承担, 这里不做硬截断。
        if self.cfg["weight"].get("mode", "hard") == "soft":
            return {}
        if self.cfg["weight"].get("mode", "hard") == "quant":
            return {}
        # commit(剪枝比例变大) 后的第一步: 球心跟到 commit 后的权重。
        # 必须在投影之前滚, 否则本步会把"剪枝造成的置零"当成漂移去拉回来。
        _commit = bool(self._commit_flag)
        self._commit_flag = False
        if _commit and self.cfg["weight"].get("anchor") == "rolling":
            self._roll_weight_anchor()
        w = self.cfg["weight"]
        eps0 = float(w["epsilon0"])
        eps_floor = float(w.get("eps_floor", 0.0))
        eps = eps0
        if w["schedule"] == "tighten":
            kappa = float(w["kappa"])
            if 0.0 < kappa <= 1.0:
                # kappa 视为"结束时相对 eps0 的比例"(0.5=收紧到一半), 按 progress 线性收缩。
                # 原式 eps0*κ^-progress 在 kappa=1.0 时恒为 eps0, 收紧等于没开。
                eps = eps0 * (1.0 - (1.0 - kappa) * float(progress))
            else:
                eps = eps0 * (kappa ** -float(progress))
        elif w["schedule"] == "ratchet":
            # W1 棘轮: 半径由"上一步实测的偏离"决定, 只允许相对它放大 kappa 倍。
            # 首步无历史 -> 用 eps0 起步; eps_floor 在此口径下是相对下限(防止被锁死)。
            cap = float(w.get("eps_cap", 0.0) or 0.0)
            if self._w_dev_prev is not None:
                kappa = float(w["kappa"]) if float(w["kappa"]) > 0 else 1.0
                eps = kappa * float(self._w_dev_prev)
                if eps_floor > 0.0:
                    eps = max(eps, eps_floor)
            if cap > 0.0:
                eps = min(eps, cap)

        # eps_auto: eps = max(eps, eps_auto_mult * 单步位移_p90 的 EMA)。
        # 语义是"允许大约 mult 步的正常位移累积, 超出才钳", 因此 Adam/SGD 同一份
        # 配置都能用; 首步没有 EMA 时退回 epsilon0。
        if w.get("eps_auto", False):
            mult = float(w.get("eps_auto_mult", 8.0) or 8.0)
            if self._w_step_ema:
                eps = max(eps, mult * float(self._w_step_ema))
            cap = float(w.get("eps_cap", 0.0) or 0.0)
            if cap > 0.0:
                eps = min(eps, cap)

        viol, clamped, skipped = 0, 0, 0
        with torch.no_grad():
            pairs = self._pairs
            deltas = [p.data - a for p, a in pairs]
            dn = torch.stack(torch._foreach_norm(deltas, 2.0))
            nnz_now = torch.stack([torch.count_nonzero(p.data).double() for p, _ in pairs])
            an = self._anchor_norm_t
            # 结构变了(剪枝把某些通道置零)就跳过: 此时"偏离"是剪枝造成的,
            # 不是训练漂移, 投影它等于把剪枝撤销。实测在 joint 段每步会
            # 误伤 43 个张量, 所以这条判据是必需的, 不是可选优化。
            valid = (an > 0) & (nnz_now == self._anchor_nnz_t)
            limit = eps * an
            if eps_floor > 0:
                limit = limit.clamp(min=eps_floor)   # 小范数张量留一个绝对预算, 不被冻死
            over = valid & (dn > limit)
            spec_mod = 0
            masked_n = 0
            if self._spec_mode != "none" or self._spec_mask_inner:
                # 谱几何: 越界判据换成谱域的, 钳制逐张量就地做(不再整体等比缩放)。
                # eps / eps_floor / valid 全部沿用上面同一套口径, 只有几何形状不同。
                _oidx = []
                for _i, (_p, _a) in enumerate(pairs):
                    if not bool(valid[_i]):
                        # 剪枝层: 只有显式打开 mask_inner 才投影(否则维持"整层跳过")
                        if not (self._spec_mask_inner and bool(an[_i] > 0)):
                            continue
                        _v, _m = self._spec_project_one(_p, _a, eps, eps_floor)
                        if _v:
                            _oidx.append(_i)
                        if _m:
                            spec_mod += 1
                            masked_n += 1
                        continue
                    _v, _m = self._spec_project_one(_p, _a, eps, eps_floor)
                    if _v:
                        _oidx.append(_i)
                    if _m:
                        spec_mod += 1
                over = torch.zeros_like(valid)
                if _oidx:
                    over[_oidx] = True
                self._spec_refresh = False
            viol = int(over.sum())
            skipped = int((~valid).sum())
            n_valid = int(valid.sum())
            # 全量越界 = 每一步每个张量都被钳住 = 训练被冻结, 这个状态必须吼一声,
            # 否则只有 w_viol 与 w_clamped 两个数相等时才能从日志里反推出来。
            # eps_auto 头两步还没攒到 EMA, 会先全钳一次, 那不是故障, 所以关掉时才告警。
            if n_valid >= 8 and viol >= n_valid and not w.get("eps_auto", False):
                self._warn_once("w1_frozen",
                                f"ε-球全量越界({viol}/{n_valid}, eps={eps:.4f}): "
                                f"每步都钳等于冻结训练; 打开 weight.eps_auto 或调大 epsilon0")
            # 诊断用: nnz 差异张量个数(区分"结构真变了但 an>0 判据漏判"和"nnz 根本没变")
            n_diff = int((nnz_now != self._anchor_nnz_t).sum())
            idx = over.nonzero().flatten().tolist()   # 整个投影只在这里同步一次
            dev = (dn / an)[valid]                    # 逐层偏离量, 机制是否真的在约束就看它
            dev_mean = float(dev.mean()) if dev.numel() else 0.0
            dev_max = float(dev.max()) if dev.numel() else 0.0
            if dev.numel() >= 2:
                dev_med = float(dev.median())
                dev_p90 = float(torch.quantile(dev, 0.9))
                n_over1 = int((dev > 1.0).sum())
            else:
                dev_med, dev_p90, n_over1 = dev_mean, dev_max, 0
            # 单步位移: 与锚点无关, 只量"这一步优化器把权重挪了多远", eps_auto 的半径由它定。
            # 用 _foreach_sub + _foreach_norm 批量算, 每步只多一次栈归一, 没有 .item() 同步。
            if self._w_prev_clone is not None and len(self._w_prev_clone) == len(pairs):
                sdel = torch._foreach_sub([p.data for p, _ in pairs], self._w_prev_clone)
                sn = torch.stack(torch._foreach_norm(sdel, 2.0))
                sdev = (sn / an)[valid]
                if sdev.numel():
                    s_p90 = float(torch.quantile(sdev, 0.9))
                    self._w_step_ema = (s_p90 if self._w_step_ema is None
                                        else 0.9 * float(self._w_step_ema) + 0.1 * s_p90)
            self._w_prev_clone = [p.data.detach().clone() for p, _ in pairs]
            if idx and self._spec_mode == "none":
                # p + delta*(limit/dn - 1) == a + delta*(limit/dn), 不需要再减一次 a
                ratios = (limit[idx] / dn[idx]) - 1.0
                sub_deltas = [deltas[i] for i in idx]
                sub_params = [pairs[i][0].data for i in idx]
                torch._foreach_mul_(sub_deltas, ratios.unbind())
                torch._foreach_add_(sub_params, sub_deltas)
                clamped = len(idx)
            elif self._spec_mode != "none":
                clamped = spec_mod
        self._note_event(skipped)
        # W1 棘轮用: 记录本次实测偏离(p90 比 max 抗单层异常), 供下一步/下一期定半径
        self._w_dev_prev = dev_p90
        # 结构变了(skipped>0 表示相对锚点有通道被置零) -> 兜底再滚一次;
        # 主路径是上面的 commit 标志(cooldown 段两者都不触发, 球心冻结)。
        if skipped > 0 and self.cfg["weight"].get("anchor") == "rolling":
            self._roll_weight_anchor()
        return {"w_viol": viol, "w_clamped": clamped, "w_skip": skipped,
                "w_masked": masked_n,
                "w_commit": int(_commit), "w_nnz_diff": n_diff,
                "eps": eps, "eps0": eps0, "prog": float(progress),
                "w_step_ema": float(self._w_step_ema or 0.0),
                "w_dev_mean": dev_mean, "w_dev_max": dev_max,
                "w_dev_med": dev_med, "w_dev_p90": dev_p90, "w_dev_gt1": n_over1}

    # ---- 机制体检: 中间量落盘 ----
    def emit_diag(self, epoch, step, stats, extra=None):
        """每 N 步写一条 JSONL。判"机制是否合理"用的是这里的量, 不是 val acc:
        组内退化率 D_group 说明 GRPO 有没有在空转; adv_std/adv_zero 说明优势是否
        塌成常数; w_dev_mean/max 说明参数层约束是真在拉还是在放; 逐层 feat_* 给出
        层间偏离比; ref_kl 给出压缩后策略漂移。
        """
        if not self._jsonl_on:
            return
        if step % self._jsonl_every:
            return
        rec = {"epoch": epoch, "step": step}
        rec.update(stats)
        if extra:
            rec.update(extra)
        try:
            d = os.path.dirname(self._diag_path)
            if d and not os.path.isdir(d):
                os.makedirs(d, exist_ok=True)
            with open(self._diag_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        except Exception as e:                     # 落盘失败不该拖垮训练
            self._warn_once("diag_io", f"机制体检 JSONL 写不进去({e}), 已关闭")
            self._jsonl_on = False

    def _warn_once(self, key, msg):
        if key in self._warned:
            return
        self._warned.add(key)
        self.log("DISTILL", "[WARN] " + msg)
