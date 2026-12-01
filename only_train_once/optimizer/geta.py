import logging
import math
import os
from contextlib import contextmanager

import numpy as np
import torch
from torch.optim.optimizer import required

from only_train_once.transform import (
    TensorTransform,
    tensor_transformation_param_group,
)

from only_train_once.utils.log_switches import on as _log_on
from only_train_once.utils.log_switches import every as _log_every
from only_train_once.quantization.bitwidth import bit_width_from_qparams

from .base_hybrid_sparse_optimizer import BaseHybridSparseOptimizer
from .importance_score import set_log_dir as _set_score_log_dir

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
) if not logging.getLogger().handlers else None


class RCAJSController:
    """
    [DACO - RCAJS] Rate-Control Adaptive Joint Sparsity (RCAJS)
    Lagrangian KL-divergence closed-loop controller for adaptive pruning.

    论文核心:
        - 目标: min  KL(p_target || p_curr) + λ * stability_term
        - 提前停止: 当 C_curr <= C_target 时停止
        - 自适应剪枝率: r_p = r_base * exp(-β_p * Δ_p)
        - 位宽自适应: φ_b 阈值触发位宽缩减
    """

    def __init__(
        self,
        total_groups: int,
        target_sparsity: float,
        beta_p: float = 0.1,
        lambda_stability: float = 0.1,
        phi_b_threshold: float = 0.8,
        verbose: bool = False,
        device: str = "cuda",
    ):
        self.total_groups = total_groups
        self.target_sparsity = target_sparsity  # 目标稀疏度 (0~1)
        # 与 compute_period_budget_groups / compute_cum_target_groups 统一用 round，
        # 避免目标 1.5 组时控制器要剪 2 组、预算策略却只允许剪 1 组。
        target_pruned = int(round(target_sparsity * total_groups))
        self.target_num_groups = total_groups - target_pruned  # 目标重要组数
        self.beta_p = beta_p  # 自适应速率系数
        self.lambda_stability = lambda_stability  # Lagrangian 稳定性权重
        self.phi_b_threshold = phi_b_threshold  # 位宽自适应触发阈值
        self.verbose = verbose
        self.device = device
        self.logger = logging.getLogger("DACO.rcajs")

        # 状态追踪
        self.history_sparsity = []  # 历史稀疏度记录
        self.history_delta_p = []   # 历史 Δ_p = target - current
        self.history_prune_rate = []  # 历史剪枝率
        self.current_sparsity = 0.0
        self.curr_pruning_rate = 0.05  # 初始剪枝率 (cosine 基础值)
        self.early_stopped = False

        # KL 散度追踪
        self.prev_kl_div = None
        self.kl_window_size = 5
        self.kl_history = []
        # 分数分布诊断 (只记录, 不参与决策)
        self.prev_score_dist = None   # 上一期的概率分布, 用于算 KL(P_t || P_{t-1})
        self.kl_uniform = 0.0
        self.norm_entropy = 1.0
        self.kl_prev = float("nan")

        # 可选摊平闸门(默认关闭)。RCAJS 的本意是"gap 大就剪得多"的闭环自适应,
        # 前期 rate 高于 fixed 是设计使然而非缺陷, 因此不得默认改写它的节奏。
        # 只有配置显式给 pace_factor 时才启用; periods_left 由外部每期写入。
        self.periods_left = None
        self.pace_factor = None
        # BN 重估事件标志: commit 后置 True, 训练侧用完清掉
        self._bn_recalib_needed = False
        # 总期数: 用于把 target 按余弦形状摊到整段(need/剩余余弦份额)
        self.total_periods = None
        # 每期闭环因子的轨迹 f_t = Ψ * exp(βΔ_p), 用于把"震荡"累积进形状本身。
        # 只作为权重被累积, 不直接改总量, 所以末端仍严格等于 target。
        self._feedback_track = []

        # 位宽自适应
        self.bit_layers_below_max_count = 0
        self.bit_layers_total_count = 0
        self.bit_reduction_triggered = False
        # --- 相位锚点 / 减速守卫 / 尾段补账（默认全旧口径，不影响存量结果）---
        self.phase_shift = 0.0             # 余弦相位提前量 [0,0.5]: 越大减速越早
        self.guard_enabled = False
        self.guard_triggers = {}
        self.guard_slow_factor = 0.5
        self.guard_hold_left = 0
        self.guard_last = {}
        self.guard_events = []
        self.tail_repay = True

    def configure_guard(self, phase_shift=None, guard_cfg=None, tail_repay=None):
        """装配"相位锚点 + 减速守卫 + 尾段补账"，三者默认都保持旧口径。

        guard_cfg 形如:
            {"enabled": true, "slowdown_factor": 0.5,
             "triggers": {"acc": {"drop": 3.0, "hold": 2},
                          "bit": {"drop": 1.0, "hold": 2}}}
        triggers 的 key 是信号名（acc / bit / 任意自定义），drop 是"比上一期下降多少
        就触发"（acc 用百分点、bit 用 bit 数），hold 是触发后维持慢速的期数。
        这样以后接"位宽掉太快也缓一下"只需要多一条 trigger，不用改预算逻辑。
        """
        if phase_shift is not None:
            self.phase_shift = max(0.0, min(0.5, float(phase_shift)))
        if tail_repay is not None:
            self.tail_repay = bool(tail_repay)
        if isinstance(guard_cfg, dict):
            self.guard_enabled = bool(guard_cfg.get("enabled", False))
            self.guard_slow_factor = float(guard_cfg.get("slowdown_factor", 0.5))
            trig = guard_cfg.get("triggers") or {}
            self.guard_triggers = {}
            for _k, _v in trig.items():
                if isinstance(_v, dict):
                    self.guard_triggers[str(_k)] = {
                        "drop": float(_v.get("drop", 0.0)),
                        "hold": max(1, int(_v.get("hold", 1))),
                    }
        if self.guard_enabled:
            self.logger.info(
                f"[RCAJS] guard on phase_shift={self.phase_shift} "
                f"slow={self.guard_slow_factor} triggers={self.guard_triggers} "
                f"tail_repay={self.tail_repay}"
            )

    def configure_guard_from_args(self, args):
        """从 train.py 的 args 装配；compression 段优先，其次顶层同名键。"""
        _cj = getattr(args, "compression", None)
        _src = _cj if isinstance(_cj, dict) else {}
        self.configure_guard(
            phase_shift=_src.get("prune_phase_shift",
                                 getattr(args, "prune_phase_shift", None)),
            guard_cfg=_src.get("prune_guard", getattr(args, "prune_guard", None)),
            tail_repay=_src.get("prune_tail_repay",
                                getattr(args, "prune_tail_repay", None)),
        )

    def report_signal(self, kind, value, period=-1):
        """训练侧每期回传一个可观测量：acc(百分点) / bit(平均位宽) / 自定义名。

        只比较"比上一期掉多少"，触发后把本期额度压到 slowdown_factor 并维持
        hold 期；少剪的组数由 compute_period_budget_groups 的尾段补账追回。
        """
        if not self.guard_enabled or value is None:
            return
        _trig = self.guard_triggers.get(str(kind))
        if _trig is None:
            return
        try:
            _v = float(value)
        except (TypeError, ValueError):
            return
        _prev = self.guard_last.get(str(kind))
        self.guard_last[str(kind)] = _v
        if _prev is None or _trig["drop"] <= 0:
            return
        _drop = _prev - _v
        if _drop >= _trig["drop"]:
            self.guard_hold_left = max(self.guard_hold_left, _trig["hold"])
            self.guard_events.append((int(period), str(kind), round(_drop, 3)))
            self.logger.info(
                f"[DACO][GUARD] period={period} kind={kind} drop={_drop:.3f} "
                f"-> slow x{self.guard_slow_factor} hold={_trig['hold']}"
            )
    def compute_current_sparsity(self, num_pruned_groups: int) -> float:
        """计算当前稀疏度 = 已剪枝组数 / 总组数"""
        self.current_sparsity = num_pruned_groups / max(self.total_groups, 1)
        return self.current_sparsity

    def compute_delta_p(self) -> float:
        """
        计算稀疏度偏差 Δ_p = target_sparsity - current_sparsity
        正偏差 → 需要更多剪枝；负偏差 → 剪枝过度
        """
        delta_p = self.target_sparsity - self.current_sparsity
        return delta_p

    def compute_stability_term(self) -> float:
        """
        稳定性项: 基于历史稀疏度变化的波动程度
        Ψ_stability = exp(-σ(Δ_p_history))
        波动小 → Ψ 接近 1（鼓励继续剪枝）
        波动大 → Ψ 接近 0（抑制激进剪枝）
        """
        if len(self.history_delta_p) < 2:
            return 1.0
        delta_p_arr = np.array(self.history_delta_p[-self.kl_window_size:])
        std_delta = np.std(delta_p_arr)
        stability_term = math.exp(-std_delta)
        return max(0.1, stability_term)  # 下限 0.1

    def compute_kl_divergence(self, score_dist: torch.Tensor) -> float:
        """分数分布诊断 (只记录, 不参与任何决策)。

        原口径存在两个问题:
          1. 反了: KL(P||U) 越小是"分布更接近均匀", 原注释写的是"越不均匀";
          2. 无信息量: softmax 的锐度由分数绝对值决定, 实测 kl≈1e-4, 说明
             softmax 后几乎完全均匀 —— 该值主要在反映"分数整体量级",
             而不是"分组之间有没有区分度"。

        改为先做尺度无关标准化 (z-score 后再 softmax), 输出三个量:
          kl_uniform   : KL(P||U), 现在反映区分度, 越集中越大
          norm_entropy : H(P)/log(N), 1=完全均匀(没区分度), 0=单点集中
          kl_prev      : KL(P_t||P_{t-1}), 分布稳定性, 越小说明选择依据越稳

        返回值仍为 kl_uniform, 对外接口不变。
        """
        x = score_dist.flatten().float()
        n = int(x.numel())
        if n < 2:
            return 0.0

        # 尺度无关: 减均值除标准差后再 softmax, 否则量纲完全支配结果
        x = (x - x.mean()) / (x.std() + 1e-8)
        probs = torch.nn.functional.softmax(x, dim=0).cpu().numpy()
        probs = np.maximum(probs, 1e-10)  # 避免 log(0)

        uniform = 1.0 / n
        kl_uniform = float(np.sum(probs * np.log(probs / uniform)))

        # 归一化熵: 1=完全均匀(无区分度), 0=完全集中
        norm_entropy = float(-np.sum(probs * np.log(probs)) / math.log(n))
        norm_entropy = min(1.0, max(0.0, norm_entropy))

        # 与上一期分布比: 反映"选择依据是否稳定"
        kl_prev = float("nan")
        if self.prev_score_dist is not None and len(self.prev_score_dist) == n:
            q = np.maximum(np.asarray(self.prev_score_dist, dtype=np.float64), 1e-10)
            kl_prev = float(np.sum(q * np.log(q / probs)))
        self.prev_score_dist = probs.astype(np.float64)

        self.kl_uniform = kl_uniform
        self.norm_entropy = norm_entropy
        self.kl_prev = kl_prev

        # 滑动平均
        self.kl_history.append(kl_uniform)
        if len(self.kl_history) > self.kl_window_size:
            self.kl_history.pop(0)

        return kl_uniform

    def should_early_stop(self, num_active_redundant: int) -> bool:
        """
        提前停止判断: 当剩余待剪枝冗余组数 <= 0 时停止（即已无冗余组可剪）
        论文条件: C_curr <= C_target → 无更多冗余组需要剪枝时停止
        """
        if num_active_redundant <= 0:
            self.early_stopped = True
            if self.verbose:
                target_redundant = self.total_groups - self.target_num_groups
                self.logger.info(
                    f"[DACO][RCAJS] early_stop triggered: active_redundant={num_active_redundant}<=0 "
                    f"pruned={target_redundant - num_active_redundant} "
                    f"target_keep={self.target_num_groups} target_redundant={target_redundant}"
                )
            return True
        return False

    def compute_cum_target_groups(self, total_groups: int) -> int:
        """
        到本期为止"应该累计剪掉的组数"(整数)。

        设计: 每期保底 1 组 + 剩余按余弦权重分配。

        - 纯余弦份额(旧版)在末段每期增量会掉到 1 组以下, round 之后就是 0,
          于是出现 6~14 期空转 —— 任何一期完全不剪都是不希望发生的,
          因为"这一期什么都没做"等于白白消耗一个训练期。
        - 因此把总预算拆成两部分: 先给每期 1 组(共 T 组)作为地板,
          再用余弦权重分配剩下的 (target*n - T) 组。余弦份额保证前多后少,
          地板保证末段仍然是每期 1 组而不是 0 组。
        - 若 target*n < T(目标太稀, 每期 1 组都不够分), 退化为"每期 1 组,
          剪到 target 就停", 由 remain_to_target 截断。

        返回的是"累计位置"而不是"本期增量", 所以取整误差不跨期累积。
        """
        T = int(self.total_periods or self.periods_left or 1)
        t = max(0, min(T - 1, T - int(self.periods_left or T)))
        N = int(round(self.target_sparsity * total_groups))
        if N >= T:
            extra = N - T
            w_all = sum(1.0 + math.cos(math.pi * k / T) for k in range(T))
            w_cum = sum(1.0 + math.cos(math.pi * k / T) for k in range(t + 1))
            frac = w_cum / max(w_all, 1e-9)
            return int(round((t + 1) + extra * frac))
        return int(min(t + 1, N))

    def compute_period_budget_groups(self, total_groups: int,
                                     num_pruned_groups: int) -> int:
        """本期应该剪掉多少个组 —— 计划(余弦) + 地板(每期1组) + 闭环 + 守卫, 四者合一。

        N_total = target * n, N_floor = T, N_extra = N_total - N_floor(按余弦分配)。
        余弦只决定形状(前多后少), 地板保证任何一期都不空转。

        本期额度 = 计划累计(t_shape+1 + N_extra*frac) - 已剪, 所以"少剪了"会自然变成
        下一期的欠账。尾段(max(2, T//5) 期)改为把欠账按剩余期均摊, 避免末尾一期突击。

        phase_shift>0 时余弦相位提前, 减速更早到来, 且不引入任何反馈环。
        实测 0.4 臂 ep25 已完成目标 74%, 形状相位只走 50%, 减速段整体落在容量悬崖之后。

        减速守卫(guard) 在外部报告 acc/bit 信号后触发, 把当期额度压到 slow_factor,
        维持 hold 期; 少剪的部分由上面同一套欠账机制追回。
        """
        T = int(self.total_periods or self.periods_left or 1)
        N = int(round(self.target_sparsity * total_groups))
        if N <= 0:
            return 0
        if num_pruned_groups >= N:
            return 0
        # 目标太稀: 每期 1 组都不够分, 就每期 1 组剪到 target 为止
        if N < T:
            return 1

        t = max(0, min(T - 1, T - int(self.periods_left or T)))
        # 形状相位: 余弦只决定"前多后少", 相位偏移让减速更早到来。
        # phase_shift=0 是原口径; 0.25 时 ep25 的余弦权重从 1.0 降到 0.29,
        # 跨 0.30 那段自动变慢, 且不引入"剪得多->相位进得快->剪更多"的正反馈。
        t_shape = t
        N_floor = T
        N_extra = N - N_floor
        pruned_extra = max(0, num_pruned_groups - t)   # 前 t 期已按地板剪掉 t 组

        # 尾段补账: 最后 max(2, T//5) 期把"目标 - 实际"的欠账按剩余期均摊
        if self.tail_repay and t >= T - max(2, T // 5):
            _left = max(1, T - t)
            _debt = N - num_pruned_groups
            return int(max(0, min(_debt, math.ceil(_debt / _left))))
        if t >= T - 1:
            return int(N - num_pruned_groups)      # 最后一期清空余量

        delta_p = self.target_sparsity - (num_pruned_groups / max(total_groups, 1))
        stability = self.compute_stability_term()
        f = stability * math.exp(self.beta_p * delta_p)
        f = min(2.0, max(0.5, float(f)))

        # 闭环作用在"累积形状"上: 当期乘数会被"剩余预算"立刻抵消, 等于没有闭环。
        # 把 f 折进余弦权重累积后, 震荡大(f<1)时进度曲线后移, 形状真的变化。
        if len(self._feedback_track) <= t:
            while len(self._feedback_track) < t:
                self._feedback_track.append(1.0)
            self._feedback_track.append(f)
        else:
            self._feedback_track[t] = f

        w_cum = 0.0
        w_all = 0.0
        for k in range(T):
            wk = 1.0 + math.cos(math.pi * min(1.0, k / T + self.phase_shift))
            fk = self._feedback_track[k] if k < len(self._feedback_track) else 1.0
            w_all += wk * fk
            if k <= t_shape:
                w_cum += wk * fk
        frac = w_cum / max(w_all, 1e-9)

        # 累计目标已含地板项 (t_shape+1): 本期额度 = 计划位置 - 已剪, 不额外 +1,
        # 否则地板被重复计入, 每期多剪 1 组并跨期累积(实测 ep12 就漂移 12 组)。
        cum_target = (t_shape + 1) + N_extra * frac
        K = max(1, int(round(cum_target)) - num_pruned_groups)

        # 减速守卫: 触发期把额度压到 slow_factor, 差额由尾段补账追回
        if self.guard_hold_left > 0:
            K = max(1, int(round(K * self.guard_slow_factor)))
            self.guard_hold_left -= 1

        # 给后面的每一期留至少 1 组, 避免把预算提前吃光导致末段空转
        if self.periods_left and int(self.periods_left) > 1:
            reserve = int(self.periods_left) - 1
            K = min(K, N - reserve - num_pruned_groups)
        K = max(1, K)
        return int(min(K, N - num_pruned_groups))


    def compute_adaptive_prune_rate(self, base_rate: float = None) -> float:
        """
        [核心] 自适应剪枝率计算 — Lagrangian 闭环控制

        公式: r_p = r_base * exp(-β_p * Δ_p) * Ψ_stability

        - Δ_p > 0 (稀疏度不足): exp(-β*Δ) < 1 → 加速剪枝
        - Δ_p < 0 (过度剪枝): exp(-β*Δ) > 1 → 减速/回退
        - Ψ_stability < 1 (波动大): 进一步抑制激进剪枝
        """
        if self.early_stopped:
            return 0.0

        delta_p = self.compute_delta_p()
        stability_term = self.compute_stability_term()

        if base_rate is None:
            # 余弦形状摊开 + 震荡微调。
            # 原式 0.01 + 0.07*(1+cos)/2 在未剪时给出 0.08/期, 是绝对速率而非"占目标的份额":
            # 30 期 × 0.08 = 2.4 = target 0.3 的 8 倍 -> 实测 ep9 就剪满 0.2991。
            # 现改为: 把"还差多少"按余弦权重摊到剩余各期, 使 ∫rate = target。
            #   w_t = 1 + cos(pi*t/T)          (t=0 最大, t=T 趋零 -> 前多后少)
            #   rate_t = (target - current) * w_t / Σ_{k=t}^{T-1} w_k
            # 再乘 stability_term 做震荡微调(震荡大则减速), exp(βΔ) 仅保留极小增益。
            if self.periods_left is not None and self.periods_left > 0:
                _T = int(self.total_periods or self.periods_left)
                _t = max(0, min(_T - 1, _T - int(self.periods_left)))
                _need = max(0.0, self.target_sparsity - self.current_sparsity)
                _w_t = 1.0 + math.cos(math.pi * _t / _T)
                _w_rem = sum(1.0 + math.cos(math.pi * k / _T) for k in range(_t, _T))
                base_rate = _need * _w_t / max(_w_rem, 1e-9)
            else:
                progress = min(1.0, self.current_sparsity / max(self.target_sparsity, 0.01))
                base_rate = 0.01 + 0.07 * (1 + math.cos(math.pi * progress)) / 2

        # Lagrangian 自适应修正
        adaptive_factor = math.exp(self.beta_p * delta_p)
        self.curr_pruning_rate = base_rate * adaptive_factor * stability_term

        # 可选摊平闸门(默认关闭, 见 __init__ 说明): 开启后 rate 不超过
        # "剩余预算按剩余期数均摊"的 pace_factor 倍。不开时保留 RCAJS 原始节奏。
        _cap = 0.15
        if (self.pace_factor is not None and self.periods_left is not None
                and self.periods_left > 0):
            _remain = max(0.0, self.target_sparsity - self.current_sparsity)
            _per_period = _remain / max(int(self.periods_left), 1)
            _cap = min(_cap, self.pace_factor * _per_period)
        # 硬约束: 剪枝率上限
        self.curr_pruning_rate = np.clip(
            self.curr_pruning_rate, 0.001, max(float(_cap), 0.001))

        return self.curr_pruning_rate

    def update_bit_adaptive(self, bit_layers_dict: dict, max_bit: int = 16,
                            allow_repeat: bool = False):
        """
        位宽自适应触发判断: 当 φ_b (低于 max_bit 的层比例) > φ_b_threshold 时
        触发 bit_reduction。

        allow_repeat=False(step 档): 整个训练只触发一次(原行为, 保持旧实验可复现);
        allow_repeat=True (auto 档): 每期重新判定, 否则触发过一次后阈值永远失效。
        """
        if not bit_layers_dict:
            return False

        below_max_count = 0
        total_count = 0
        for layer_name, bits in bit_layers_dict.items():
            if isinstance(bits, dict) and "weight" in bits:
                if bits["weight"] < max_bit:
                    below_max_count += 1
                total_count += 1
            elif isinstance(bits, (int, float)):
                if bits < max_bit:
                    below_max_count += 1
                total_count += 1

        if total_count == 0:
            return False

        phi_b = below_max_count / total_count
        self.bit_layers_below_max_count = below_max_count
        self.bit_layers_total_count = total_count

        should_trigger = (phi_b > self.phi_b_threshold) and (
            allow_repeat or not self.bit_reduction_triggered)
        # 结构化日志: 记录 φ_b 实测值 (无论是否触发), 便于敏感性分析
        if _log_on("rcajs", "debug"):
            self.logger.info(
                f"[DACO][RCAJS] bit_adaptive check: phi_b={phi_b:.4f} threshold={self.phi_b_threshold} "
                f"below_max={below_max_count}/{total_count} max_bit={max_bit} trigger={should_trigger}"
            )
        if should_trigger:
            self.bit_reduction_triggered = True

        return should_trigger

    def step(
        self,
        num_pruned_groups: int,
        score_dist: torch.Tensor = None,
        base_rate: float = None,
    ) -> dict:
        """
        RCAJS 一步更新: 更新状态、返回自适应剪枝率

        Returns:
            dict: {
                'prune_rate': float,          # 自适应剪枝率
                'current_sparsity': float,     # 当前稀疏度
                'delta_p': float,              # 稀疏度偏差
                'stability_term': float,       # 稳定性项 Ψ
                'kl_div': float,               # KL 散度
                'early_stop': bool,            # 是否提前停止
                'bit_adaptive_trigger': bool,  # 是否触发位宽自适应
            }
        """
        # 1. 更新当前稀疏度
        self.compute_current_sparsity(num_pruned_groups)
        delta_p = self.compute_delta_p()

        # 2. 记录历史
        self.history_sparsity.append(self.current_sparsity)
        self.history_delta_p.append(delta_p)

        # 3. 计算 KL 散度（如果提供了分数分布）
        kl_div = 0.0
        if score_dist is not None:
            kl_div = self.compute_kl_divergence(score_dist)

        # 4. 提前停止检查
        target_redundant = self.total_groups - self.target_num_groups
        num_active_redundant = target_redundant - num_pruned_groups
        early_stop = self.should_early_stop(num_active_redundant)

        # 5. 计算自适应剪枝率
        prune_rate = self.compute_adaptive_prune_rate(base_rate)
        stability_term = self.compute_stability_term()

        # 6. 记录
        self.history_prune_rate.append(prune_rate)

        return {
            "prune_rate": prune_rate,
            "current_sparsity": self.current_sparsity,
            "delta_p": delta_p,
            "stability_term": stability_term,
            "kl_div": kl_div,
            "early_stop": early_stop,
            "bit_adaptive_trigger": False,  # 由外部调用 update_bit_adaptive 设置
        }

    def get_summary(self) -> dict:
        """返回 RCAJS 控制器状态摘要"""
        return {
            "total_groups": self.total_groups,
            "target_sparsity": self.target_sparsity,
            "current_sparsity": self.current_sparsity,
            "delta_p": self.compute_delta_p(),
            "curr_pruning_rate": self.curr_pruning_rate,
            "stability_term": self.compute_stability_term(),
            "early_stopped": self.early_stopped,
            "bit_adaptive_triggered": self.bit_reduction_triggered,
            "history_len": len(self.history_sparsity),
        }


class BudgetPolicy:
    """每期剪枝预算策略接口。

    输入: 全局重要度分数 + 已剪组数; 输出: (本期可剪组数 K, 诊断 state)。
    state 必须含 prune_rate / current_sparsity / delta_p / stability_term /
    kl_div / early_stop —— 这六个键被 [DACO][RCAJS] 日志与早停判定直接读取,
    新增策略若缺键会在日志处抛 KeyError(有意为之, 静默缺键比报错更危险)。
    """

    name = "base"

    def __init__(self, opt):
        self.opt = opt

    def step(self, scores, pruned_count):
        raise NotImplementedError


class FixedBudgetPolicy(BudgetPolicy):
    """纯 GETA: 只读预生成的固定预算数组, 完全不碰 RCAJS 闭环。

    baseline 臂必须是这个模式, 否则 exp(-beta*delta_p)/Psi 仍会改写剪枝节奏。
    """

    name = "fixed"

    def step(self, scores, pruned_count):
        opt = self.opt
        K = int(opt.active_num_redundant_groups[opt.curr_pruning_period])
        state = {
            "prune_rate": 0.0,
            "current_sparsity": pruned_count / max(opt.total_num_groups, 1),
            "delta_p": 0.0, "stability_term": 1.0, "kl_div": 0.0,
            "early_stop": False,
        }
        return K, state


class RCAJSBudgetPolicy(BudgetPolicy):
    """DACO: Lagrangian 闭环决定本期组数。

    K 用"累计目标 - 已剪"而不是 ceil(rate*n): 后者每期向上取整, T 期累积会
    系统性多剪(实测 60 期里 46 期就触顶, 后 14 期空转)。对"剩余到目标的组数"取小,
    而不是对固定预算取小, 否则 periods 很大时自适应项被线性预算永久压住。
    """

    name = "rcajs"

    def step(self, scores, pruned_count):
        opt = self.opt
        opt.rcajs.periods_left = max(
            1, int(getattr(opt, "pruning_periods", 1)) - int(opt.curr_pruning_period))
        opt.rcajs.total_periods = max(1, int(getattr(opt, "pruning_periods", 1)))
        state = opt.rcajs.step(num_pruned_groups=pruned_count, score_dist=scores)
        adaptive_K = opt.rcajs.compute_period_budget_groups(opt.total_num_groups, pruned_count)
        remain_to_target = max(
            0, (opt.rcajs.total_groups - opt.rcajs.target_num_groups) - pruned_count)
        return int(min(adaptive_K, remain_to_target)), state


BUDGET_POLICIES = {"fixed": FixedBudgetPolicy, "rcajs": RCAJSBudgetPolicy}


def make_budget_policy(name, opt):
    cls = BUDGET_POLICIES.get(str(name))
    if cls is None:
        raise ValueError(
            "prune_budget 只能是 %s, got %r" % (sorted(BUDGET_POLICIES), name))
    return cls(opt)



class GETA(BaseHybridSparseOptimizer):
    """
    GETA: General and Efficient Training framework that Automates
    joint structured pruning and quantization.
    """

    def __init__(
        self,
        params,
        variant="sgd",
        lr=required,
        lr_quant=1e-3,
        first_momentum=None,
        second_momentum=None,
        dampening=None,
        weight_decay=None,

        diffusion_noise_init=1e-4,
        diffusion_noise_ratio=0.5,
        diffusion_steps=None,

        target_group_sparsity=0.5,
        start_projection_step=0,
        projection_steps=1,
        projection_periods=1,
        start_pruning_step=1,
        pruning_steps=1,
        pruning_periods=1,
        group_divisible=1,
        importance_score_criteria="default",
        bit_reduction=2,
        min_bit_wt=2,
        max_bit_wt=16,
        min_bit_act=2,
        max_bit_act=16,
        bit_schedule="step",
        grad_clip_min=-1.0,
        grad_clip_max=1.0,
        verbose="False",  # if verbose="False", no information is printed
        device="cuda",
        log_dir="outputs",
    ):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        # 分数记录目录跟随 log_dir (避免多实验写同一 temp/ 冲突)
        _set_score_log_dir(os.path.join(self.log_dir, "scores"))
        self.logger = logging.getLogger(self.__class__.__name__)
        self.start_projection_step = start_projection_step
        self.projection_steps = projection_steps
        self.projection_periods = projection_periods
        self.projection_period_duration = (
            self.projection_steps // self.projection_periods
        )
        self.start_pruning_step = start_pruning_step
        self.pruning_periods = int(
            max(1, pruning_periods)
        )  # How many periods that the pruning last for.
        self.pruning_steps = pruning_steps
        self.pruning_period_duration = (
            self.pruning_steps // self.pruning_periods
        )  # How many pruning steps for each period
        self.curr_pruning_period = 0  # Track pruning period
        self.lr_quant = lr_quant
        self.bit_reduction = bit_reduction
        self.min_bit_wt = min_bit_wt  # Minimum bit width for weights
        self.max_bit_wt = max_bit_wt  # Maximum bit width for weights
        # 位宽逐步逼近(train.py 构造后注入): 每投影期每层位宽最多降这么多 bit, None=关闭
        self.bit_anneal_step = None

        # 单期只许降一档: train.py 在每个 epoch 开始写 _epoch_idx, 两条降档通道
        # (优化器内 RCAJS bit_adaptive / train.py 的 rcajs_phi_scheduler) 共用此标记.
        # 否则同一期各扣一次 -> 实测 16->14->12, 每期掉 2 档.
        self._epoch_idx = None
        self._last_drop_epoch = None
        self.min_bit_act = min_bit_act  # Minimum bit width for activations
        self.max_bit_act = max_bit_act  # Maximum bit width for activations
        # 位宽上限的下降方式:
        #   "step" 每期无条件降 bit_reduction (GETA 原始行为, 保持旧实验可复现)
        #   "auto" 只有 phi_b 越阈才降, 上限维持不动(让量化在位宽上自由学习)
        self.bit_schedule = bit_schedule
        # 每层(参数组)独立位宽上限, 默认 off; off 时所有路径与历史臂逐位一致
        self.bit_cap_mode = "off"
        self.bit_cap_default = None
        self.bit_cap_map = {}
        self.bit_cap_drop_threshold = 2.0
        self.bit_cap_slow_layers = []
        self.bit_cap_slow_interval = 4
        self.bit_cap_pin = True
        self.bit_cap_floor_map = {}
        self.bit_cap_step = 1
        self.bit_cap_floor = 2
        self._bit_cap_tight = {"weight": {}, "act": {}}
        self.grad_clip_min = grad_clip_min
        self.grad_clip_max = grad_clip_max
        self.verbose = verbose
        self.device = device
        self.pruned_group_idxes = list()
        self.gamma = 0.0
        self.d_quant = 0.0
        # 一次性告警标志: 组内暂时没有量化层时跳过 d_quant 解算(见 compute_gamma_d)
        self._noqm_warned = False
        self.bit_layers = {}  # Store the bit width for each layer

        self.diffusion_noise_init = diffusion_noise_init
        # 噪声倍率: 相对基准 0.5 的倍数。0.5(设计基准)->1.0x, 1.0->2x, 0->不加噪。
        # 原来这个键只是死参数(噪声公式里没有它), 现在真的进噪声尺度。
        self.diffusion_noise_ratio = diffusion_noise_ratio
        self.diffusion_steps = diffusion_steps if diffusion_steps is not None else pruning_steps

        self.logger.info(f"Diffusion SGLD Enabled: Init Noise={self.diffusion_noise_init}")

        if importance_score_criteria == "default":
            self.importance_score_criteria = {
                "magnitude": 0.2,
                "avg_magnitude": 0.2,
                "cosine_similarity": 0.2,
                "taylor_first_order": 0.2,
                "taylor_second_order": 0.2,
            }
        else:
            self.importance_score_criteria = importance_score_criteria
        self.logger.info("Setup GETA")
        self.logger.info(f"importance_score_criteria: {self.importance_score_criteria}")
        self.logger.info(f"start_projection_step: {start_projection_step}")
        self.logger.info(f"projection_steps: {projection_steps}")
        self.logger.info(f"projection_periods: {projection_periods}")
        self.logger.info(f"start_pruning_step: {start_pruning_step}")
        self.logger.info(f"pruning_steps: {pruning_steps}")
        self.logger.info(f"pruning_periods: {self.pruning_periods}")
        self.logger.info(f"pruning_period_duration: {self.pruning_period_duration}")

        super(GETA, self).__init__(
            params=params,
            variant=variant,
            lr=lr,
            first_momentum=first_momentum,
            second_momentum=second_momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            target_group_sparsity=target_group_sparsity,
            group_divisible=group_divisible,
        )

        for param_group in self.param_groups:
            param_group["important_idxes"] = [
                i for i in range(param_group["num_groups"])
            ]
            param_group["active_redundant_idxes"] = list()
            param_group["pruned_idxes"] = list()
            param_group["importance_scores"] = dict()
            param_group["lr_quant"] = lr_quant

        self.active_num_redundant_groups = list()
        # Set up active number redundant groups for each pruning period
        groups_sum = 0
        for p in range(self.pruning_periods):
            if p == self.pruning_periods - 1:
                self.active_num_redundant_groups.append(
                    self.target_num_redundant_groups - groups_sum
                )
            else:
                self.active_num_redundant_groups.append(
                    self.target_num_redundant_groups // self.pruning_periods
                )
                groups_sum += self.active_num_redundant_groups[p]
        self.logger.info(
            f"Target redundant groups per period: {self.active_num_redundant_groups}"
        )

        # --- [DACO - RCAJS] Lagrangian KL-divergence 控制器初始化 ---
        self.rcajs = RCAJSController(
            total_groups=self.total_num_groups,
            target_sparsity=target_group_sparsity,
            beta_p=0.1,
            lambda_stability=0.1,
            phi_b_threshold=0.8,
            verbose=(verbose == "True"),
            device=device,
        )
        self.logger.info(
            f"[RCAJS] 控制器初始化: total_groups={self.total_num_groups}, "
            f"target_sparsity={target_group_sparsity}, beta_p=0.1"
        )

    @contextmanager
    def safe_open_file(self, filename, mode="a"):
        file = None
        try:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            file = open(filename, mode)
            yield file
        except IOError as e:
            self.logger.error(f"Error opening file {filename}: {e}")
        finally:
            if file is not None:
                file.close()

    def _get_diffusion_decay_factor(self):
        """计算扩散噪声的衰减系数 (Cosine Schedule: 1.0 -> 0.0)"""
        # 设定扩散开始时间 (通常与投影或剪枝开始时间对齐)
        start_step = self.start_pruning_step
        current_t = self.num_steps - start_step

        # 还没开始或已经结束 -> 不加噪
        if current_t < 0 or current_t >= self.diffusion_steps:
            return 0.0

        # 余弦退火计算
        decay = 0.5 * (1 + math.cos(math.pi * current_t / self.diffusion_steps))
        return decay

    def grad_clipping(self):
        grad_clip_min = self.grad_clip_min
        grad_clip_max = self.grad_clip_max
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = p.grad.clamp(min=grad_clip_min, max=grad_clip_max)

    def _select_redundant_capped(self, scores, cap_ratio, want):
        """带"每层已剪组比例 ≤ cap_ratio"硬约束的冗余组选择。

        为什么需要: 50% 口径实测 layer3.0.conv2 的输入通道死亡率(f_in)到 0.875,
        layer3.2.conv2 0.812, 而 layer2.x 只有 0.03~0.25 —— 全局按绝对重要度排序时,
        深层因激活幅度小被整层判冗余, 等价于把这一层摘掉(f_in→1 时该 conv 只剩
        常数映射)。这里按分数升序(最冗余优先)逐层卡配额, 超配额候选跳过。

        cap_ratio <= 0 时不会走到这里(调用方直接用原 topk, 保持历史逐位一致)。
        """
        idx2group = {}
        quota = {}
        for gi, group in enumerate(self.param_groups):
            if not (group["is_prunable"] and not group["is_auxiliary"]):
                continue
            n = max(1, int(group["num_groups"]))
            allowed = int(cap_ratio * n)
            used = len(group["pruned_idxes"]) + len(group["active_redundant_idxes"])
            quota[gi] = max(0, allowed - used)
            for _i, gidx in enumerate(group["global_idxes"]):
                idx2group[int(gidx)] = gi
        want = int(want)
        _n_layer = len(quota)
        self.logger.info(
            f"[DACO][PRUNE] cap quotalayers={_n_layer} "
            f"total_quota={sum(quota.values())} want={want}"
        )
        order = torch.argsort(scores).detach().cpu().numpy()
        pruned_set = set(int(i) for i in self.pruned_group_idxes)
        picked = []
        for gidx in order:
            if len(picked) >= want:
                break
            gi = idx2group.get(int(gidx))
            if gi is None or quota.get(gi, 0) <= 0:
                continue
            if int(gidx) in pruned_set:
                continue
            picked.append(int(gidx))
            quota[gi] -= 1
        return picked[:want]

    def _size_bias_factor(self, beta):
        """按每输出通道的元素数 e_i 给重要度打折: factor_i = (mean(e)/e_i)**beta。

        动机(docs/ANALYSIS 86): 单轴定律按"死通道个数"计成本(每 pp -0.22pt), 而双轴
        拟合显示同 dead% 下 elem0 更高(死的是宽通道)残差更正(每 pp +0.15pt)。于是把
        通道重要度按 e^-beta 折价, 让宽通道在同重要度下先被剪 -> 同通道预算下多杀元素。
        beta==0 完全等价旧行为(不构造任何张量, 不影响历史可复现性)。
        """
        prunable = [g for g in self.param_groups
                    if g["is_prunable"] and not g["is_auxiliary"]]
        n_all = sum(int(v.numel()) for v in self.global_scores)
        key = (round(float(beta), 6), len(prunable), n_all)
        cache = self.__dict__.setdefault("_size_bias_cache", {})
        if key in cache:
            return cache[key]
        sizes = []
        for g in prunable:
            n = max(1, int(g["num_groups"]))
            e = 1.0
            for p in g.get("params", []):
                if hasattr(p, "dim") and p.dim() == 4:
                    e = max(e, float(p.numel()) / float(n))
            sizes.extend([e] * n)
        fac = None
        if len(sizes) == n_all:
            t = torch.tensor(sizes, dtype=torch.float32)
            t = (t / t.mean()).pow(-float(beta))
            fac = t / t.mean()
        else:
            self.logger.info("[DACO][PRUNE] size_bias skipped: sizes=%d n_groups=%d"
                             % (len(sizes), n_all))
        cache[key] = fac
        return fac

    def identify_redundant_groups(self):
        global_scores = torch.cat(self.global_scores, dim=0)
        # ---- prune_size_bias: 宽通道优先(同重要度下先剪元素多的通道) ----
        _sb = float(getattr(self, "prune_size_bias", 0.0) or 0.0)
        if abs(_sb) > 1e-12:
            _fac = self._size_bias_factor(_sb)
            if _fac is not None:
                _fac = _fac.to(global_scores.device)
                # 实测: 候选组的 important 分常常整批为 0(已被 γ 压死的组), 纯乘法无法
                # 在 0 之间区分大小 -> 加一个相对 eps 让尺寸偏置充当 tie-break。
                _eps = 1e-6 * max(float(global_scores.max().item()), 1e-12)
                global_scores = (global_scores + _eps) * _fac
                if _log_on("prune", "debug"):
                    self.logger.debug(
                        "[DACO][PRUNE] size_bias beta=%.2f factor min=%.3f max=%.3f mean=%.3f"
                        % (_sb, float(_fac.min()), float(_fac.max()), float(_fac.mean())))

        curr_active_num_redundant_groups = self.active_num_redundant_groups[
            self.curr_pruning_period
        ]

        # 预算模式: 交给策略对象 (fixed=纯 GETA 固定数组 / rcajs=DACO 闭环)。
        # 新增预算策略 = 在 BUDGET_POLICIES 注册一个类, 这里不再出现第三种分支。
        budget_mode = str(getattr(self, "prune_budget", "rcajs"))
        policy = getattr(self, "_budget_policy", None)
        if policy is None or getattr(policy, "name", "") != budget_mode:
            policy = make_budget_policy(budget_mode, self)
            self._budget_policy = policy
        curr_active_num_adaptive, rcajs_state = policy.step(
            global_scores, len(self.pruned_group_idxes))
        if rcajs_state["early_stop"]:
            curr_active_num_adaptive = 0
            self.logger.info(
                f"[RCAJS] Period {self.curr_pruning_period} 提前停止: "
                f"sparsity={rcajs_state['current_sparsity']:.3f}, "
                f"Δ_p={rcajs_state['delta_p']:.4f}, "
                f"Ψ={rcajs_state['stability_term']:.3f}, "
                f"KL={rcajs_state['kl_div']:.4f}"
            )

        # 结构化日志: 每个 period 都记录 RCAJS 全状态 (供敏感性分析)
        self.logger.info(
            f"[DACO][RCAJS] period={self.curr_pruning_period} "
            f"rate={rcajs_state['prune_rate']:.4f} "
            f"fixed={curr_active_num_redundant_groups} adaptive={curr_active_num_adaptive} "
            f"sparsity={rcajs_state['current_sparsity']:.4f} target={self.rcajs.target_sparsity:.4f} "
            f"delta_p={rcajs_state['delta_p']:+.4f} "
            f"psi={rcajs_state['stability_term']:.4f} "
            f"kl={rcajs_state['kl_div']:.4f} "
            f"pruned_total={len(self.pruned_group_idxes)}"
        )

        # 位宽分布摘要
        _wbits = [v.get("weight") for v in self.bit_layers.values()
                  if isinstance(v, dict) and v.get("weight") is not None]
        if _wbits:
            self.logger.info(
                f"[DACO][BITDIST] period={self.curr_pruning_period} "
                f"avg={sum(_wbits)/len(_wbits):.2f} min={min(_wbits)} max={max(_wbits)} "
                f"max_bit_wt={self.max_bit_wt} n_layers={len(_wbits)}"
            )

        # --- 确定 top-K 冗余组 ---
        # 【Bug Fix】torch.topk K 越界时直接崩溃，加安全边界
        curr_K = len(self.pruned_group_idxes) + curr_active_num_adaptive
        actual_K = min(curr_K, len(global_scores))
        _cap = float(getattr(self, "prune_layer_cap", 0.0) or 0.0)
        if _cap > 0.0:
            top_indices = self._select_redundant_capped(global_scores, _cap, actual_K)
            self.logger.info(
                f"[DACO][PRUNE] layer_cap={_cap:.2f} want={curr_active_num_adaptive} "
                f"picked={len(top_indices)} (配额拦截 = 结构性保层, 预算不回收)")
        else:
            _, top_indices = torch.topk(-global_scores, actual_K)
            top_indices = top_indices.cpu().numpy()
            top_indices = np.setdiff1d(top_indices, self.pruned_group_idxes)[
                :curr_active_num_adaptive
            ].tolist()
        self.pruned_group_idxes.extend(top_indices)
        self.logger.info(
            f"[DACO][PRUNE] period={self.curr_pruning_period} "
            f"requested={curr_active_num_adaptive} actual_pruned={len(top_indices)} "
            f"cumulative_pruned={len(self.pruned_group_idxes)} "
            f"actual_K={actual_K} global_scores={len(global_scores)}"
        )

        for group in self.param_groups:
            if group["is_prunable"] and not group["is_auxiliary"]:
                global_active_redundant_idx = np.intersect1d(
                    top_indices, group["global_idxes"]
                )
                group["active_redundant_idxes"] = (
                    global_active_redundant_idx - group["global_start_idx"]
                ).tolist()
                # Refine important_idx by group_divisible
                if group["num_groups"] < self.group_divisible:
                    group["active_redundant_idxes"].clear()
                    group["pruned_idxes"].clear()
                else:
                    curr_num_important_groups = len(group["important_idxes"])
                    trial_num_important_groups = curr_num_important_groups - len(
                        group["active_redundant_idxes"]
                    )
                    if (
                        trial_num_important_groups % self.group_divisible != 0
                        or trial_num_important_groups <= 0
                    ):
                        ratio = (
                            trial_num_important_groups // self.group_divisible + 1
                        )  # Add one will preserve more groups, otherwise will slim more.
                        refined_num_important_groups = None
                        if ratio <= 1 or trial_num_important_groups == 0:
                            refined_num_important_groups = max(
                                int(self.group_divisible), 1
                            )
                        else:
                            refined_num_important_groups = max(
                                int(ratio * self.group_divisible),
                                int(self.group_divisible),
                            )
                        refined_num_important_groups = min(
                            group["num_groups"], refined_num_important_groups
                        )
                        refined_num_active_redundant_groups = (
                            group["num_groups"]
                            - len(group["pruned_idxes"])
                            - refined_num_important_groups
                        )
                        self.target_num_redundant_groups += (
                            refined_num_active_redundant_groups
                            - len(group["active_redundant_idxes"])
                        )
                        group["active_redundant_idxes"] = group[
                            "active_redundant_idxes"
                        ][:refined_num_active_redundant_groups]
                group["important_idxes"] = [
                    i
                    for i in group["important_idxes"]
                    if (
                        i not in group["active_redundant_idxes"]
                        and i not in group["pruned_idxes"]
                    )
                ]

    def commit_redundant_idxes(self):
        # 这里是真的动了结构(通道置零), BN 的 running stats 从这一刻起才失配。
        # 置位后由训练侧在 eval 前重估一次, 而不是每期盲重估(后者会抹掉滑动平均)。
        self._bn_recalib_needed = True
        for group in self.param_groups:
            if group["is_prunable"] and not group["is_auxiliary"]:
                # 去重: 正常路径 top_indices 已 setdiff 掉已剪组, active 与 pruned 不会相交;
                # 但 resume/外部注入 active 时可能重叠, 重复索引会让 important_idxes
                # 与 len(pruned) 口径各自自洽却与账本不一致(实测 [0,1,2,3,0])。
                _pr = group["pruned_idxes"]
                _pr.extend(
                    i for i in group["active_redundant_idxes"].copy()
                    if i not in _pr
                )
                group["active_redundant_idxes"].clear()
                group["important_idxes"] = [
                    i
                    for i in range(group["num_groups"])
                    if i not in group["pruned_idxes"]
                ]
                group["importance_scores"].clear()

    def quantize_weight(self, param_group, target_name):
        is_quantize = False  # Check if the "target_name" layer involves quantization
        t_quant = None
        if "weight" not in target_name:
            return False, None
        # 【性能】原实现每次调用全扫两遍 p_names(每步每参数一次 -> O(P^2)); 这里按
        # group 结构缓存 {layer_name: {kind: tensor}}, 结构不变即命中缓存。
        _qc = self.__dict__.setdefault("_qparam_bucket", {})
        _sig = (len(param_group["p_names"]),
                param_group["p_names"][0] if param_group["p_names"] else "",
                param_group["p_names"][-1] if param_group["p_names"] else "")
        _map = _qc.get(_sig)
        if _map is None:
            _map = {}
            for _ii, _pn in enumerate(param_group["p_names"]):
                _ln = ".".join(_pn.split(".")[:-1])
                if "d_quant_wt" in _pn:
                    _slot = _map.setdefault(_ln, {})
                    _slot["d_quant"] = _ii
                    _slot["_q"] = True
                elif "t_quant_wt" in _pn:
                    _map.setdefault(_ln, {})["t_quant"] = _ii
                elif "q_m_wt" in _pn:
                    _map.setdefault(_ln, {})["q_m"] = _ii
                elif "weight" in _pn:
                    _map.setdefault(_ln, {})["weight"] = _ii
            _qc[_sig] = _map
        quantize_layer_name = None
        for _ln, _slot0 in _map.items():
            if _slot0.get("_q") and _ln in target_name:
                quantize_layer_name = _ln
                is_quantize = True
                break

        if not is_quantize:
            return is_quantize, None
        else:
            _slot = _map.get(quantize_layer_name, {})
            d_quant = param_group["params"][_slot["d_quant"]].data
            t_quant = param_group["params"][_slot["t_quant"]].data
            q_m = param_group["params"][_slot["q_m"]].data
            weight = param_group["params"][_slot["weight"]].data

            with torch.no_grad():
                quantized_weight = self._quantize_helper(
                    weight, d_quant, q_m, t_quant=t_quant
                )

            return is_quantize, quantized_weight

    def _log_redundant_norm(self, param_group, t):
        """诊断: 冗余组 vs 存活组的幅度比(按 group 的语义维度测, 不是 dim0)。

        γ 生效时冗余组应逐步趋近 0; ratio 长期停在 1 附近说明衰减没打在该打的地方。
        """
        # 开关关闭时直接返回: 这里每 20 步对每个 group 跑一遍 abs().mean(),
        # 只靠 handler 层过滤只能省掉 print, 省不掉这些 tensor 运算和字符串拼装。
        if not _log_on("gamma"):
            return
        idx = param_group["active_redundant_idxes"]
        if not idx:
            return
        ratios = []
        with torch.no_grad():
            for p_name, p, p_transform in zip(
                    param_group["p_names"], param_group["params"],
                    param_group["p_transform"]):
                if "weight" not in p_name or p.dim() < 2 or "quant" in p_name:
                    continue
                _dim = 1 if (p_transform == TensorTransform.TRANSPOSE and p.dim() >= 2) else 0
                _n = p.shape[_dim]
                # 【口径修复】用累积衰减集合: 当期 active 集合每 20 步换一批新通道,
                # 在它上面测 ratio 永远≈1, 看不到衰减是否累积。
                _acc = self.__dict__.get("_decay_track", {}).get(p_name)
                _idx = sorted(set(int(x) for x in idx)
                              | (set(int(x) for x in _acc) if _acc else set()))
                _idx = [x for x in _idx if 0 <= x < _n]
                keep_idx = [k2 for k2 in range(_n) if k2 not in _idx]
                if not keep_idx or not _idx:
                    continue
                _t = p.data.transpose(0, 1) if _dim == 1 else p.data
                red = _t[_idx].abs().mean().item()
                kep = _t[keep_idx].abs().mean().item()
                ratios.append(red / max(kep, 1e-12))
        if not ratios:
            return
        rs = sorted(ratios)
        # 【堆积输出】同一步内每个 param_group 各调一次本方法, 先累积到实例缓冲,
        # 换 step 时再由 _flush_gamma_buf 按频率合并成一条(原行为每 20 步每 group 一条,
        # 1 期约 95 条; 改后每 GETA_GAMMA_LOG_EVERY(默认 100)步 1 条)。
        _buf = self.__dict__.setdefault(
            "_gamma_buf", {"step": None, "t": None, "rs": [], "groups": 0})
        if _buf["step"] != self.num_steps:
            self._flush_gamma_buf()
            _buf["step"] = self.num_steps
            _buf["t"] = t
            _buf["rs"] = []
            _buf["groups"] = 0
        _buf["rs"].extend(rs)
        _buf["groups"] += 1

    _GAMMA_LOG_EVERY = 100

    def _flush_gamma_buf(self):
        """把上一步累积的 GAMMA 快照按频率合并成一条日志。

        - 频率: 只有 step % GETA_GAMMA_LOG_EVERY == 0 的步才输出(默认 100), 其余丢弃;
          gamma 开关关掉时不会走到这里。
        - 合并: 同一步内所有 param_group 的 ratio 并成一个序列, 输出全局 min/median/max;
          gamma 取该步最后一次 compute_gamma_d 的结果(各 group 原本也不同, 只看量级)。
        """
        _buf = self.__dict__.get("_gamma_buf")
        if not _buf or not _buf.get("rs"):
            return
        step = _buf["step"]
        # 频率来源: config debug.log_every.gamma > GETA_GAMMA_LOG_EVERY > 类默认 100
        try:
            every = int(_log_every("gamma", self._GAMMA_LOG_EVERY))
        except Exception:
            every = self._GAMMA_LOG_EVERY
        if every > 0 and step is not None and (step % every) != 0:
            _buf["rs"] = []
            return
        # 2026-11-29 收口: 纯量化臂(target_group_sparsity=0 且一组都没剪)里 gamma
        # 没有任何动力学, 这行只是每 300 步的日志噪音。剪枝真的在跑时才输出。
        if not getattr(self, "pruned_group_idxes", None) and \
                float(getattr(self, "target_group_sparsity", 0.0) or 0.0) <= 0.0:
            _buf["rs"] = []
            return
        _rs = sorted(_buf["rs"])
        self.logger.info(
            f"[DACO][GAMMA] step={step} t={_buf['t']} gamma={self.gamma:.4e} "
            f"groups={_buf['groups']} n_param={len(_rs)} "
            f"ratio_min={_rs[0]:.3e} median={_rs[len(_rs) // 2]:.3e} max={_rs[-1]:.3e} "
            f"n_gt_half={sum(1 for r in _rs if r > 0.5)} merged=1"
        )
        _buf["rs"] = []

    def compute_gamma_d(self, param_group, active_redundant_idxes, bit_range):
        t_quant = None
        qm_list = []
        layer_name_list = []  # Store layers with quantization mapping
        prune_param_clip_list = []  # Store prunable parameter clipping values
        prune_param_grad_list = []  # Store prunable parameter gradients
        prune_param_res_list = []  # Store prunable parameter residual values
        prune_param_clip_redundant_list = []
        prune_param_res_redundant_list = []
        prune_param_grad_redundant_list = []

        ###########################################
        ####  Layers with quantization mapping ####
        ###########################################
        for p_name in param_group["p_names"]:
            if "d_quant_wt" not in p_name:
                continue
            layer_name = ".".join(p_name.split(".")[:-1])
            if layer_name not in layer_name_list:
                layer_name_list.append(layer_name)

        # 【性能】原实现对每个量化层都遍历一遍全组 p_names(22 层 x ~60 参数; 每步 5 次
        # compute_gamma_d -> 上千次子串比较, cProfile 里占 opt 的 36%)。这里把
        # "layer_name -> 命中的 p 索引列表" 一次建好并按模型结构缓存; 每步只遍历命中项。
        # 注意保持旧语义(子串匹配, 一个 p 可同时命中多个层), 桶内按 p_names 原顺序,
        # 因此 append 顺序与旧实现完全一致(数值 bit-exact)。
        _bsig = (tuple(layer_name_list), len(param_group["p_names"]))
        _bcache = self.__dict__.setdefault("_gamma_buckets", {})
        _bhit = _bcache.get(_bsig)
        if _bhit is None:
            _bl = {}
            for _ln in layer_name_list:
                _bl[_ln] = [_i for _i, _pn in enumerate(param_group["p_names"])
                            if _ln in _pn]
            _um = []
            for _i, _pn in enumerate(param_group["p_names"]):
                if not any(_ln in _pn for _ln in layer_name_list):
                    _um.append(_i)
            _bhit = (_bl, _um)
            _bcache[_bsig] = _bhit
        _bl, _unmapped = _bhit

        for layer_name in layer_name_list:
            _idx_list = _bl.get(layer_name)
            if not _idx_list:
                continue
            for _i in _idx_list:
                p_name = param_group["p_names"][_i]
                p = param_group["params"][_i]
                if "d_quant_wt" in p_name:
                    d_quant = p.data
                if "t_quant_wt" in p_name:
                    t_quant = p.data
                if "q_m_wt" in p_name:
                    q_m = p.data
                    qm_list.append(q_m.detach().reshape(-1))
                if "weight" in p_name:
                    weight = p.data
            for _i in _idx_list:
                p_name = param_group["p_names"][_i]
                p = param_group["params"][_i]
                p_transform = param_group["p_transform"][_i]
                if "weight" in p_name:
                    clipped_weight = self._clip_helper(weight, q_m, t_quant=t_quant)
                    prune_param_clip_list.append(clipped_weight.data)
                    residual_weight = self._residual_helper(
                        weight, d_quant, q_m, t_quant=t_quant
                    )
                    prune_param_res_list.append(residual_weight)
                    prune_param_grad_list.append(param_group["grad_variant"][p_name])
                elif p_transform != 1:
                    prune_param_clip_list.append(p.data)
                    prune_param_res_list.append(
                        torch.tensor([0.0]).to(p.device).expand_as(p.data)
                    )
                    prune_param_grad_list.append(param_group["grad_variant"][p_name])

        ###########################################
        ### Layers without quantization mapping ###
        ###########################################
        for _i in _unmapped:
            p_name = param_group["p_names"][_i]
            p = param_group["params"][_i]
            prune_param_clip_list.append(p.data)
            prune_param_res_list.append(
                torch.tensor([0.0]).to(p.device).expand_as(p.data)
            )
            prune_param_grad_list.append(param_group["grad_variant"][p_name])

        # Access values at redundant indices
        for i in range(len(prune_param_clip_list)):
            prune_param_clip_redundant_list.append(
                prune_param_clip_list[i][active_redundant_idxes]
            )
            prune_param_res_redundant_list.append(
                prune_param_res_list[i][active_redundant_idxes]
            )
            prune_param_grad_redundant_list.append(
                prune_param_grad_list[i][active_redundant_idxes]
            )

        # Get flattened value with its norm
        flatten_clip = torch.cat(
            [tensor.flatten() for tensor in prune_param_clip_redundant_list]
        )
        flatten_grad = torch.cat(
            [tensor.flatten() for tensor in prune_param_grad_redundant_list]
        )
        flatten_res = torch.cat(
            [tensor.flatten() for tensor in prune_param_res_redundant_list]
        )
        flatten_clip_norm = torch.norm(flatten_clip, p=2)
        flatten_grad_norm = torch.norm(flatten_grad, p=2)
        flatten_res_norm = torch.norm(flatten_res, p=2)

        eps = 1e-8
        cosine_similarity_clip = torch.div(
            torch.dot(flatten_clip, flatten_grad),
            torch.max(flatten_clip_norm, torch.tensor(eps).to(flatten_clip.device))
            * flatten_grad_norm,
        )
        cosine_similarity_res = torch.div(
            torch.dot(flatten_res, flatten_grad),
            torch.max(flatten_res_norm, torch.tensor(eps).to(flatten_res.device))
            * flatten_grad_norm,
        )

        eta = 0.999
        zeta = 0.9
        forget_rate = 1.0
        # 修复: 这里原本用有符号均值 mean(flatten_clip), 冗余组本来就是幅值近对称的小权重,
        # 有符号均值天然≈0, 于是 forget_rate 恒被置 0 -> γ 全程为 0 -> period 内的
        # 逐步衰减完全没发生, period 末 commit 退化成硬切(实测 ratio 恒≈1, val 0.89->0.17)。
        # 判据应看幅值: 只有当冗余块真的全是 0 时才跳过。
        _all_zero_block = torch.mean(flatten_clip.abs()).item() < 1e-8
        if _all_zero_block:
            forget_rate = 0.0
        else:
            if torch.isinf(cosine_similarity_clip) or torch.isnan(
                cosine_similarity_clip
            ):
                self.logger.warning(
                    "cosine_similarity_clip is inf or nan, setting forget rate to 0.0"
                )
                forget_rate = 0.0
            elif cosine_similarity_clip >= 0.0 and cosine_similarity_clip <= 1.0:
                t = (
                    self.num_steps - self.start_pruning_step
                ) % self.pruning_period_duration
                forget_rate = 1.0 - (self.pruning_period_duration - t - 1.0) / (
                    self.pruning_period_duration - t
                )
            elif cosine_similarity_clip >= -1.0 and cosine_similarity_clip < 0.0:
                forget_rate = (
                    -(1 - eta)
                    * param_group["lr"]
                    * flatten_grad_norm
                    / (cosine_similarity_clip * flatten_clip_norm)
                )
            else:
                # 修复: 原 assert 1==2 会中断 200 epoch 训练, 改为跳过该步 forget_rate=0
                cos_val = cosine_similarity_clip.item() if hasattr(cosine_similarity_clip, 'item') else float(cosine_similarity_clip)
                # 修复(15:20): 该分支在 quant_mode=none 下**每步**都命中, WARNING 刷满日志
                # (实测 step=621..624 连着四条), 且 prepare 阶段重定向后还会折断行。
                # 只报首次, 之后累计计数; 计数在 period 末由 [DECAY] 汇总量带出。
                if not getattr(self, "_oob_cos_warned", False):
                    self.logger.warning(
                        f"[DACO][GAMMA] step={self.num_steps} unexpected_cos_sim={cos_val:.4e} "
                        f"grad_norm={flatten_grad_norm.item():.4e} clip_norm={flatten_clip_norm.item():.4e} "
                        f"-> forget_rate=0.0 (skip, no crash); 之后同类越界只静默计数"
                    )
                    self._oob_cos_warned = True
                    self._oob_cos_count = 1
                else:
                    self._oob_cos_count = int(getattr(self, "_oob_cos_count", 1)) + 1
                forget_rate = 0.0

        # 修复: γ 的设计本意是 1/(D-t) 的几何衰减(Σ_t 1/(D-t) = H_D, 连乘后剩 1/D),
        # 但 cos<0 分支给出的是 -(1-eta)*lr*grad/clip 量级(实测 1e-4~3e-3),
        # 390 步累计只有百分之几, 冗余通道压不下去, period 末照样是硬切。
        # 这里给 γ 兜一个几何衰减下限, 让它至少按计划的节奏走完。
        _t_in = (self.num_steps - self.start_pruning_step) % max(
            1, self.pruning_period_duration)
        _gamma_floor = 1.0 / float(max(1, self.pruning_period_duration - _t_in))
        # 冗余块已经全零(例如续训后重剪到已剪过的组)时不能兜下限: forget_rate 抬到 >0
        # 会走到下面的除法分支, flatten_res_norm≈0 让 d_quant 变 -inf,
        # while d_quant < d_quant_lower 里 /0.8 原地不动 —— 实测直接挂死 4 分钟无输出。
        if forget_rate < _gamma_floor and not _all_zero_block:
            forget_rate = _gamma_floor

        # Determine d_quant range
        bit_width_lower = bit_range[0]
        bit_width_upper = bit_range[1]
        # qm_list 现为逐层 q_m 张量: 一次 abs-max 覆盖全部层, 不再逐层 .item()。
        # _d_quant_helper 的张量分支全程在设备上算并返回 0 维张量(不做同步)。
        if len(qm_list) == 0:
            # 续训后 bit_layers=0(量化层还没拿到位宽), 或该 param_group 本身不含
            # q_m_wt 时, qm_list 为空。旧实现 torch.cat([]) 直接抛
            # RuntimeError: expected a non-empty list of Tensors, 把 joint 段
            # 第一步就打挂(11-25 09:44 的 lr002 臂即此)。此步量化栅格无意义,
            # 保留上一步的 d_quant, gamma 照常用。
            if not getattr(self, "_noqm_warned", False):
                self.logger.warning(
                    f"[DACO][GAMMA] step={self.num_steps} 组内无量化层(bit_layers={len(self.bit_layers)}), 跳过 d_quant 解算, 沿用 {self.d_quant}")
                self._noqm_warned = True
            return forget_rate, self.d_quant
        qm_max = torch.cat(qm_list).abs().max().reshape(())
        d_quant_upper = self._d_quant_helper(
            bit_width_lower, qm_max, t_quant
        )
        d_quant_lower = self._d_quant_helper(
            bit_width_upper, qm_max, t_quant
        )

        # Safeguard mechanism for d_quant
        if cosine_similarity_res >= 0.0 or forget_rate == 0.0:
            d_quant = d_quant_upper
        else:
            d_quant = (
                -zeta
                * eta
                * param_group["lr"]
                * flatten_grad_norm
                / (forget_rate * cosine_similarity_res * flatten_res_norm)
            )
            while d_quant < d_quant_lower:  # Avoid quant step size d being too small.
                forget_rate = forget_rate * 0.8
                d_quant = d_quant / 0.8
                # 非有限值(-inf/nan)除以 0.8 不会变, 原来的 while 会永久打转; 这里兜住。
                if not torch.isfinite(d_quant):
                    self.logger.warning(
                        f"[DACO][GAMMA] step={self.num_steps} d_quant={d_quant} 非有限, "
                        f"回退 d_quant_lower")
                    d_quant = d_quant_lower
                    break
            d_quant = min(
                d_quant_upper, d_quant
            )  # Avoid quant step size d being too large.

        return forget_rate, d_quant

    def _bit_cap_of(self, layer_name, kind="weight"):
        """该层(参数组)当前的位宽上限。

        per_layer 模式下 = min(层覆盖值/默认值, 全局档位, 已被收紧的值)；
        非 per_layer 时直接回全局档位，保证历史臂行为不变。
        """
        mode = str(getattr(self, "bit_cap_mode", "off") or "off").lower()
        base = (int(self.max_bit_wt) if kind == "weight"
                else int(getattr(self, "max_bit_act", 16)))
        if mode != "per_layer":
            return base
        k = "weight" if kind == "weight" else "act"
        _def = getattr(self, "bit_cap_default", None)
        _def = base if _def is None else int(_def)
        # 激活侧可单独给表(bit_cap_map_act); 未给时与权重共用一张表
        _map = getattr(self, "bit_cap_map", {}) or {}
        if kind != "weight":
            _map = getattr(self, "bit_cap_map_act", None) or _map
        cap = int((_map or {}).get(layer_name, _def))
        cap = min(cap, base)
        tight = getattr(self, "_bit_cap_tight", {}).get(k, {}).get(layer_name)
        if tight is not None:
            cap = min(cap, int(tight))
        return max(cap, int(getattr(self, "bit_cap_floor", 2)))

    def update_bit_caps(self, bit_layers):
        """每期一次的"平滑下降": 各层按自己的车道降上限, 不做全局一刀切。

        动机(用户口径): 全局约束会把需要高精度的层一起压低; 这里让大部分层每期降
        bit_cap_step, 少数层(bit_cap_slow_layers, 如 conv1)每 bit_cap_slow_interval 期
        才降一格, 于是"能压的先压下去, 该保的慢慢降"。

        每层下限 = bit_cap_floor_map.get(layer, bit_cap_floor)。
        仅在 bit_cap_mode=per_layer 时生效; 每期最多一次(curr_pruning_period 去重)。
        """
        if str(getattr(self, "bit_cap_mode", "off") or "off").lower() != "per_layer":
            return 0
        if not isinstance(bit_layers, dict) or not bit_layers:
            return 0
        pid = int(getattr(self, "curr_pruning_period", -1))
        if self.__dict__.get("_bit_cap_last_period") == pid:
            return 0
        self._bit_cap_last_period = pid
        n_period = self.__dict__.setdefault("_bit_cap_n_period", 0)
        self._bit_cap_n_period = n_period + 1

        step = int(getattr(self, "bit_cap_step", 1))
        if step <= 0:
            # 0 = 不下降: 上限固定, 等价"纯分层定宽"(只放开需要高精度的层)
            return 0
        slow = set(getattr(self, "bit_cap_slow_layers", []) or [])
        iv = max(1, int(getattr(self, "bit_cap_slow_interval", 4)))
        fl_floor = int(getattr(self, "bit_cap_floor", 2))
        fl_map = getattr(self, "bit_cap_floor_map", {}) or {}
        cur_store = self.__dict__.setdefault("_bit_cap_tight", {"weight": {}, "act": {}})
        changed = []
        for layer, bits in bit_layers.items():
            if not isinstance(bits, dict):
                continue
            for kind, key in (("weight", "weight"), ("act", "activation")):
                if bits.get(key) is None:
                    continue
                cap = self._bit_cap_of(layer, kind)
                floor = max(int(fl_map.get(layer, fl_floor)),
                            int(getattr(self, "min_bit_wt", 2)) if kind == "weight"
                            else int(getattr(self, "min_bit_act", 2)))
                if layer in slow and n_period % iv != 0:
                    continue
                new = max(cap - step, floor)
                if new < cap:
                    cur_store[kind][layer] = new
                    changed.append((layer, kind, cap, new))
        from only_train_once.utils.log_switches import on as _on
        if _on("bitcap"):
            caps = [self._bit_cap_of(l, "weight") for l in bit_layers]
            self.logger.info(
                "[DACO][BITCAP] period=%s n_period=%s wt_cap[min/med/max]=%d/%d/%d "
                "changed=%d %s"
                % (pid, self._bit_cap_n_period,
                   min(caps) if caps else 0,
                   sorted(caps)[len(caps) // 2] if caps else 0,
                   max(caps) if caps else 0,
                   len(changed),
                   " ".join("%s/%s %d->%d" % c for c in changed[:8])))
        return len(changed)

    def _clamp_bit(self, raw, lo, hi, tag, layer_name, store):
        """把越界位宽钳回 [lo, hi]。

        背景(2026-11-26): [DACO][BITDIST] 曾报 max=23，超过标称上限 16。原因是
        get_bitwidth_dict 直接 round(log2(q_m/d))，而 d_quant 只在部分分支里被
        clamp 到 [d(min_bit), d(max_bit)]；层内 q_m 漂移后位宽可以无限往上跑。
        位宽一旦 23 进 self.bit_layers，会被下游 (projected gradient descent、
        压缩率统计、phi_b 计数) 当真值用。这里在"写进 bit_layers"的唯一入口钳住。
        """
        v = min(max(float(raw), float(lo)), float(hi))
        if abs(v - float(raw)) > 1e-9:
            store.append((layer_name, tag, float(raw), v))
        return int(round(v))

    def get_bitwidth_dict(self, param_group):
        """层 -> 位宽。

        性能: 原实现对每个 layer_name 再扫一遍全部 p_names(20 层 × 197 参数
        ≈ 4000 次子串匹配, 每步 2 个 group 各跑一次), 改用 _param_cache 的
        layer -> 参数索引映射, 降到 O(层数)。顺带修掉两处隐患:
          1) d_quant_wt/q_m_wt/t_quant_wt 原来在外层只初始化一次, 缺参数的层
             会沿用上一层残值(跨层串味), 现每层独立取;
          2) 量化参数 NaN/inf 时位宽助手返回 None, 这里回退上次有效位宽并 WARN
             一次(2026-11-25 lr0.1 joint 实测原本会在 geta.py:1317 崩溃)。
        """
        bit_dict = {}
        cache = self._param_cache(param_group)
        params = param_group["params"]
        last = self.__dict__.setdefault("_bit_last_valid", {})
        n_bad = 0
        _oob = self.__dict__.setdefault("_bit_oob", [])
        for layer_name, idx in cache["layers"].items():
            d_wt = params[idx["d_wt"]].data if "d_wt" in idx else None
            qm_wt = params[idx["qm_wt"]].data if "qm_wt" in idx else None
            t_wt = params[idx["t_wt"]].data if "t_wt" in idx else None
            d_act = params[idx["d_act"]].data if "d_act" in idx else None
            qm_act = params[idx["qm_act"]].data if "qm_act" in idx else None
            t_act = params[idx["t_act"]].data if "t_act" in idx else None

            bits = {}
            bw_wt = self._bit_width_helper(d_quant=d_wt, q_m=qm_wt, t_quant=t_wt)
            if bw_wt is not None:
                bits["weight"] = self._clamp_bit(
                    bw_wt, self.min_bit_wt, self._bit_cap_of(layer_name, "weight"),
                    "weight", layer_name, _oob)
                last[layer_name] = bits["weight"]
            elif d_wt is not None:
                bits["weight"] = int(last.get(layer_name, self.min_bit_wt))
                n_bad += 1

            bw_act = self._bit_width_helper(d_quant=d_act, q_m=qm_act, t_quant=t_act)
            if bw_act is not None:
                bits["activation"] = self._clamp_bit(
                    bw_act, getattr(self, "min_bit_act", 2),
                    self._bit_cap_of(layer_name, "act"), "act",
                    layer_name, _oob)
                last[layer_name + "|act"] = bits["activation"]
            elif d_act is not None:
                bits["activation"] = int(
                    last.get(layer_name + "|act", self.min_bit_act)
                )
                n_bad += 1

            bit_dict[layer_name] = bits

        if _oob and not getattr(self, "_bit_oob_warned", False):
            self._bit_oob_warned = True
            self.logger.warning(
                "[DACO][BIT] 位宽越界已钳制(共 %d 处): %s"
                % (len(_oob), ", ".join(
                    "%s/%s %.2f->%d" % (l, t, r, c) for l, t, r, c in _oob[:8]))
            )
        _oob.clear()

        if n_bad and not getattr(self, "_bit_nan_warned", False):
            self._bit_nan_warned = True
            self.logger.warning(
                "[DACO][BIT] step=%s 有 %d 处量化参数(d_quant/q_m/t_quant)出现 "
                "NaN/inf, 已回退上次有效位宽; 通常是 lr 过大或 q_m 失稳"
                "(可试 compression.qm_guard=scale)" % (self.num_steps, n_bad)
            )
        return bit_dict

    def _param_cache(self, param_group):
        """按 p_names 缓存「参数分类」与「layer -> 参数索引」映射。

        joint 阶段原实现是 `for layer_name: for p_name: if layer_name in p_name`,
        20 个量化层 × 197 个参数 × 每步多次遍历 ≈ 10 万次字符串子串匹配。
        这里以 tuple(p_names) 为键缓存, 剪枝重建 param_groups 后键变化自动失效。
        """
        key = tuple(param_group["p_names"])
        store = self.__dict__.setdefault("_param_cache_store", {})
        cache = store.get(key)
        if cache is not None:
            return cache

        layers = {}
        wt_q_idx, act_q_idx = [], []
        for i, p_name in enumerate(param_group["p_names"]):
            head, sep, tag = p_name.rpartition(".")
            if not sep:
                continue
            layer = layers.get(head)
            if layer is None:
                layer = layers[head] = {}
            if tag == "d_quant_wt":
                layer["d_wt"] = i
                wt_q_idx.append(i)
            elif tag == "t_quant_wt":
                layer["t_wt"] = i
                wt_q_idx.append(i)
            elif tag == "q_m_wt":
                layer["qm_wt"] = i
                wt_q_idx.append(i)
            elif tag == "d_quant_act":
                layer["d_act"] = i
                act_q_idx.append(i)
            elif tag == "t_quant_act":
                layer["t_act"] = i
                act_q_idx.append(i)
            elif tag == "q_m_act":
                layer["qm_act"] = i
                act_q_idx.append(i)

        cache = {
            # 只保留含量化步长的层, 其余(纯 weight/bias)无需投影
            "layers": {k: v for k, v in layers.items() if "d_wt" in v or "d_act" in v},
            "wt_q_idx": frozenset(wt_q_idx),
            "act_q_idx": frozenset(act_q_idx),
        }
        if len(store) > 8:
            store.clear()
        store[key] = cache
        return cache

    def gradient_descent_step(self, param_group):
        for p_name, p in zip(param_group["p_names"], param_group["params"]):
            if p_name not in param_group["grad_variant"]:
                continue
            if (
                param_group["weight_decay"] is not None
                and param_group["variant"] == "adamw"
            ):
                if "d_quant" in p_name or "t_quant" in p_name or "q_m" in p_name:
                    p.data.add_(
                        param_group["weight_decay"] * p.data,
                        alpha=-param_group["lr_quant"],
                    )
                else:
                    p.data.add_(
                        param_group["weight_decay"] * p.data, alpha=-param_group["lr"]
                    )

            if "d_quant" in p_name or "t_quant" in p_name or "q_m" in p_name:
                p.data.add_(
                    param_group["grad_variant"][p_name], alpha=-param_group["lr_quant"]
                )
            else:
                p.data.add_(
                    param_group["grad_variant"][p_name], alpha=-param_group["lr"]
                )

    def partial_projected_gradient_descent_step_range_wt(self, param_group):
        """Apply projected gradient descent for weight quantization parameters."""
        params = param_group["params"]
        grads = param_group["grad_variant"]
        lr, lr_quant = param_group["lr"], param_group["lr_quant"]
        wd = param_group["weight_decay"]
        apply_wd = wd is not None and param_group["variant"] == "adamw"

        cache = self._param_cache(param_group)
        wt_q_idx = cache["wt_q_idx"]

        # 性能: 参数类型预索引, 不再逐参数做 3 次字符串子串匹配
        for i, p_name in enumerate(param_group["p_names"]):
            g = grads.get(p_name)
            if g is None:
                continue
            p = params[i]
            step_lr = lr_quant if i in wt_q_idx else lr
            if apply_wd:
                p.data.add_(wd * p.data, alpha=-step_lr)
            p.data.add_(g, alpha=-step_lr)

        # Projection: 直接按 layer 索引取 q_m / t_quant, 无需嵌套扫描
        _anneal = getattr(self, "bit_anneal_step", None)
        _anchors = self.__dict__.setdefault("_bit_anchor_wt", {})
        # 锚点按"期"重置: 每期开头把锚点取成当前位宽, 期内最多降 bit_anneal_step,
        # 下一期再降一格. 若逐 step 更新锚点, 117 step/期就等于没限速.
        _ep_key = getattr(self, "_epoch_idx", None)
        if _ep_key is None:
            _ep_key = int(getattr(self, "curr_pruning_period", -1))
        if self.__dict__.get("_bit_anchor_epoch") != _ep_key:
            _anchors.clear()
            self._bit_anchor_epoch = _ep_key
        for layer_name, idx in cache["layers"].items():
            i_d = idx.get("d_wt")
            if i_d is None or "qm_wt" not in idx:
                continue
            q_m_wt = params[idx["qm_wt"]].data
            t_quant_wt = params[idx["t_wt"]].data if "t_wt" in idx else None
            d_quant_min = self._d_quant_helper(
                self._bit_cap_of(layer_name, "weight"), q_m_wt, t_quant_wt)
            if (getattr(self, "bit_cap_pin", False)
                    and str(getattr(self, "bit_cap_mode", "off")).lower() == "per_layer"):
                # 钉在 cap 上: 位宽完全由 cap 时间表决定, 不被 GD 往下拖
                d_quant_max = d_quant_min
            else:
                d_quant_max = self._d_quant_helper(self.min_bit_wt, q_m_wt, t_quant_wt)
            if _anneal is not None and t_quant_wt is not None:
                # 位宽逐步逼近: 相对上一期锚点, 本期最多降 bit_anneal_step bit.
                # 原行为下 max_bit_wt 一整档下降(如 8.7->7.68)会让所有层瞬间被压穿,
                # 这里是逐层限速, 上层上限怎么降都不会一口气掉超过 step.
                _prev = _anchors.get(layer_name)
                _cur = self._bit_width_helper(
                    d_quant=params[i_d].data, q_m=q_m_wt, t_quant=t_quant_wt)
                _base = _cur if _prev is None else float(_prev)
                if _base is not None:
                    _floor = max(_base - float(_anneal), float(self.min_bit_wt))
                    _d_cap = self._d_quant_helper(_floor, q_m_wt, t_quant_wt)
                    if _d_cap is not None:
                        d_quant_max = min(d_quant_max, _d_cap)
            params[i_d].data.clamp_(min=d_quant_min, max=d_quant_max)
            if (_anneal is not None and t_quant_wt is not None
                    and layer_name not in _anchors):
                # 锚点取"本期第一步 clamp 之前"的位宽, 期内不再刷新.
                # 若取 clamp 之后的值, 第一步允许降 1 后再在同期内继续降,
                # 实测一期会掉 ~2 bit; 取期初值才能做到"一期一格".
                if _cur is not None:
                    _anchors[layer_name] = _cur

    def _guard_qparams(self, group):
        """量化参数边界守卫 (默认关, compression.qm_guard 控制).

        背景: q_m 是"量程", t 是幂指数, 两者都由 GD 直接累加、原先没有任何边界.
        实测 (2026-11-25, lr0.02 joint) q_m 从 0.236 一路塌到 0.03 且转负,
        layer2.2.conv2 有 50~74% 权重落到饱和档; 负 q_m 更会让饱和判据恒真、
        整层塌成常数. 这里给出三档:
          none     - 原行为, 逐位不变 (历史臂复现用)
          positive - q_m >= 1e-6, t 落在 [t_lo, t_hi]
          scale    - 再加 q_m >= ratio * max|w| 的下界 (量程不许脱离权重尺度)
        """
        mode = str(getattr(self, "qm_guard", "none") or "none").lower()
        if mode == "none":
            return
        t_lo, t_hi = getattr(self, "t_clip", (0.1, 4.0))
        ratio = float(getattr(self, "qm_scale_ratio", 0.5))
        wmax = {}
        if mode == "scale":
            for p_name, p in zip(group["p_names"], group["params"]):
                if p_name.endswith("weight"):
                    v = p.detach().abs().max()
                    wmax[p_name.rsplit(".", 1)[0]] = float(v) if v.numel() else 0.0
        for p_name, p in zip(group["p_names"], group["params"]):
            if "q_m" in p_name:
                lo = 1e-6
                if mode == "scale":
                    lo = max(lo, ratio * wmax.get(p_name.rsplit(".", 1)[0], 0.0))
                p.data.clamp_(min=lo)
            elif "t_quant" in p_name:
                p.data.clamp_(min=float(t_lo), max=float(t_hi))

    def partial_projected_gradient_descent_step_range_act(self, param_group):
        # Add them as hyperparameter in hesso_quant optimizer in the future
        min_bit = self.min_bit_act
        max_bit = self.max_bit_act

        params = param_group["params"]
        names = param_group["p_names"]
        grads = param_group["grad_variant"]
        lr_quant = param_group["lr_quant"]
        wd = param_group["weight_decay"]
        apply_wd = wd is not None and param_group["variant"] == "adamw"

        cache = self._param_cache(param_group)

        # 性能: 只更新激活量化参数, 用预索引替代 3 次字符串子串匹配
        for i in cache["act_q_idx"]:
            g = grads.get(names[i])
            if g is None:
                continue
            p = params[i]
            if apply_wd:
                p.data.add_(wd * p.data, alpha=-lr_quant)
            p.data.add_(g, alpha=-lr_quant)

        # Projection: 按 layer 索引直接取 q_m_act / t_quant_act
        for layer_name, idx in cache["layers"].items():
            i_d = idx.get("d_act")
            if i_d is None or "qm_act" not in idx:
                continue
            q_m_act = params[idx["qm_act"]].data
            t_quant_act = params[idx["t_act"]].data if "t_act" in idx else None
            d_quant_min = self._d_quant_helper(
                self._bit_cap_of(layer_name, "act"), q_m_act, t_quant_act)
            if (getattr(self, "bit_cap_pin", False)
                    and str(getattr(self, "bit_cap_mode", "off")).lower() == "per_layer"):
                d_quant_max = d_quant_min
            else:
                d_quant_max = self._d_quant_helper(min_bit, q_m_act, t_quant_act)
            params[i_d].data.clamp_(min=d_quant_min, max=d_quant_max)

    def partial_projected_gradient_descent_step_fix(self, param_group, bit_dict):
        params = param_group["params"]
        names = param_group["p_names"]
        grads = param_group["grad_variant"]
        lr, lr_quant = param_group["lr"], param_group["lr_quant"]
        wd = param_group["weight_decay"]
        apply_wd = wd is not None and param_group["variant"] == "adamw"

        cache = self._param_cache(param_group)
        # 注意: fix 阶段判据是 "d_quant"/"t_quant"/"q_m"(不带 _wt/_act),
        # 权重与激活的量化参数一起走 lr_quant, 故取并集
        q_idx = cache["wt_q_idx"] | cache["act_q_idx"]

        for i, p_name in enumerate(names):
            g = grads.get(p_name)
            if g is None:
                continue
            p = params[i]
            step_lr = lr_quant if i in q_idx else lr
            if apply_wd:
                p.data.add_(wd * p.data, alpha=-step_lr)
            p.data.add_(g, alpha=-step_lr)

        # 位宽固定后把 d_quant 钳死到该位宽对应的值
        for layer_name, bits in bit_dict.items():
            idx = cache["layers"].get(layer_name)
            if idx is None:
                continue
            if "d_wt" in idx and "qm_wt" in idx:
                q_m_wt = params[idx["qm_wt"]].data
                t_quant_wt = params[idx["t_wt"]].data if "t_wt" in idx else None
                d = self._d_quant_helper(bits["weight"], q_m_wt, t_quant_wt)
                params[idx["d_wt"]].data.clamp_(min=d, max=d)
            if "d_act" in idx and "qm_act" in idx:
                q_m_act = params[idx["qm_act"]].data
                t_quant_act = params[idx["t_act"]].data if "t_act" in idx else None
                d = self._d_quant_helper(bits["activation"], q_m_act, t_quant_act)
                params[idx["d_act"]].data.clamp_(min=d, max=d)

        # 量化参数边界守卫(q_m 非负/量程贴权重量级, t 限幅); 默认关
        self._guard_qparams(param_group)

    @staticmethod
    def _bit_width_helper(d_quant=None, q_m=None, t_quant=None):
        """由量化步长/量程/幂指数反推位宽。

        防御: 三者任一为 NaN/inf (lr 过大时 q_m、d_quant 会被 GD 推爆) 时
        返回 None, 让调用方回退, 而不是把 NaN 一路传到 round() 抛
        ValueError: cannot convert float NaN to integer。
        """
        if d_quant is None:
            return None

        if t_quant is None:
            t_quant = 1.0
        try:
            q_abs = abs(float(q_m))
            d_abs = abs(float(d_quant))
            t_val = float(t_quant)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(q_abs) and math.isfinite(d_abs) and math.isfinite(t_val)):
            return None
        if q_abs < 1e-10 or d_abs < 1e-10:
            # 退化组(整层被剪空/步长为 0): 不参与位宽统计, 沿用上次有效位宽
            return None

        # Clamp exponent to avoid overflow
        _exp = t_val * math.log(max(q_abs, 1e-10))
        _exp = max(min(_exp, 50.0), -50.0)
        bit_width = float(bit_width_from_qparams(q_abs, d_abs, t_val))

        if not math.isfinite(bit_width):
            return None
        return bit_width

    @staticmethod
    def _d_quant_helper(bit_width, q_m, t_quant):
        """Calculate d_quant, using max absolute value of q_m for uniform quantization.

        性能: q_m 是 GPU 张量时全程张量运算并返回 0 维张量, 不做 .item()。
        joint 阶段每层每步要算 4 次, 20 层 × 13 参数组 = 上千次 .item(),
        等于上千次 GPU 强制同步。返回张量后可直接喂给 clamp_/clip 的 min/max。
        q_m 是 python / numpy 标量时仍返回 float, 供控制流比较使用。
        """
        # 防御: bit_width==1 时 (2**0 - 1)=0 会触发 ZeroDivisionError，
        #       钳制分母使用的有效位宽下限为 2 (与 min_bit_wt 一致)。
        eff_bw = max(bit_width, 2)
        denom = 2 ** (eff_bw - 1) - 1

        if isinstance(q_m, torch.Tensor):
            t = 1.0 if t_quant is None else t_quant
            if isinstance(t, torch.Tensor):
                t = t.reshape(()) if t.numel() == 1 else t.max()
            q_abs = torch.abs(q_m)
            q_abs = q_abs.reshape(()) if q_abs.numel() == 1 else q_abs.max()
            q_abs = q_abs.clamp(min=1e-10)
            # Clamp exponent to avoid exp overflow
            exponent = (t * torch.log(q_abs)).clamp(-50.0, 50.0)
            return (torch.exp(exponent) / denom).reshape(())

        if t_quant is None:
            t_quant = 1.0
        q_m = max(abs(q_m), 1e-10)
        exponent = t_quant * math.log(abs(q_m))
        exponent = max(min(exponent, 50.0), -50.0)
        return math.exp(exponent) / denom

    @staticmethod
    def _quantize_helper(weight, d_quant, q_m, t_quant):
        if t_quant is None:
            t_quant = 1.0
        weight_abs = torch.abs(weight)
        q_s = 0.0
        range_pow = torch.exp(t_quant * torch.log(abs(q_m - q_s)))
        input_pow = torch.exp(t_quant * torch.log(weight_abs - q_s))  # weight_abs > q_s
        output = d_quant * torch.round(input_pow.div(d_quant))
        output[weight_abs <= q_s] = 0
        output[weight_abs >= q_m] = d_quant * torch.round(range_pow.div(d_quant))
        output = torch.sign(weight) * output

        return output

    @staticmethod
    def _clip_helper(weight, q_m, t_quant):
        if t_quant is None:
            t_quant = 1.0
        weight_abs = torch.abs(weight)
        q_s = 0.0
        range_pow = torch.exp(t_quant * torch.log(abs(q_m - q_s)))
        output = torch.exp(t_quant * torch.log(weight_abs - q_s))  # weight_abs > q_s
        output[weight_abs <= q_s] = 0
        output[weight_abs >= q_m] = range_pow
        output = torch.sign(weight) * output

        return output

    @staticmethod
    def _residual_helper(weight, d_quant, q_m, t_quant):
        if t_quant is None:
            t_quant = 1.0
        weight_abs = torch.abs(weight)
        q_s = 0.0
        range_pow = torch.exp(t_quant * torch.log(abs(q_m - q_s)))
        input_pow = torch.exp(t_quant * torch.log(weight_abs - q_s))  # weight_abs > q_s
        output = torch.round(input_pow.div(d_quant)) - input_pow.div(d_quant)
        output[weight_abs <= q_s] = 0
        output[weight_abs >= q_m] = torch.round(range_pow.div(d_quant)) - range_pow.div(
            d_quant
        )
        output = torch.sign(weight) * output

        return output

    def log_qm_projection(self):
        """Log q_m during projection (每个 projection period 记一次)"""
        if not (self.num_steps >= self.start_projection_step and
                self.num_steps <= self.start_projection_step + self.projection_steps):
            return
        # 修复: 原 % 1000 在投影阶段(通常仅几步)永不触发, 改为按 period_duration 记录
        period_dur = max(self.projection_period_duration, 1)
        if (self.num_steps - self.start_projection_step) % period_dur != 0:
            return

        log_file = os.path.join(self.log_dir, f"projection_qm_{self.num_steps}.txt")
        with self.safe_open_file(log_file, "w") as f:
            curr_period = (self.num_steps - self.start_projection_step) // period_dur
            f.write(f"Step: {self.num_steps}, Projection Period: {curr_period}\n")
            f.write(f"Current max_bit_wt: {self.max_bit_wt}\n\n")
            for group in self.param_groups:
                for p_name, p in zip(group["p_names"], group["params"]):
                    if "q_m_wt" in p_name:
                        layer_name = ".".join(p_name.split(".")[:-1])
                        f.write(f"Layer: {layer_name}\n")
                        f.write(f"q_m stats: min={p.data.min().item():.6f}, ")
                        f.write(f"max={p.data.max().item():.6f}, ")
                        f.write(f"mean={p.data.mean().item():.6f}\n\n")
        self.logger.info(
            f"[DACO][PROJ] step={self.num_steps} period={curr_period} "
            f"max_bit_wt={self.max_bit_wt} log={log_file}"
        )

    def _apply_bit_drop(self, tag="rcajs"):
        """单期单降: 同一 epoch 内只允许一次 max_bit_wt -= bit_reduction."""
        ep = getattr(self, "_epoch_idx", None)
        if ep is not None and self._last_drop_epoch == ep:
            if _log_on("rcajs", "debug"):
                self.logger.info(
                    f"[DACO][RCAJS] {tag} 降档被同期闸门拦住(epoch={ep})")
            return False
        self.max_bit_wt = max(int(self.max_bit_wt) - int(self.bit_reduction),
                              int(self.min_bit_wt))
        self._last_drop_epoch = ep
        self._bit_drop_last_period = int(getattr(self, "curr_pruning_period", -1))
        return True

    def _bit_anneal_key(self):
        ep = getattr(self, "_epoch_idx", None)
        if ep is not None:
            return ep
        return int(getattr(self, "curr_pruning_period", -1))

    def _snapshot_bit_anchors(self):
        """每期开头把各层位宽记为锚点(期内不再刷新)."""
        if getattr(self, "bit_anneal_step", None) is None:
            return
        key = self._bit_anneal_key()
        if getattr(self, "_bit_anchor_epoch", None) == key:
            return
        self._bit_anchor_epoch = key
        anchors = {}
        for group in self.param_groups:
            if not group.get("is_prunable"):
                continue
            try:
                cache = self._param_cache(group)
            except (KeyError, TypeError):
                continue
            params = group["params"]
            for layer_name, idx in cache["layers"].items():
                i_d = idx.get("d_wt")
                if i_d is None or "qm_wt" not in idx:
                    continue
                cur = self._bit_width_helper(
                    d_quant=params[i_d].data, q_m=params[idx["qm_wt"]].data,
                    t_quant=params[idx["t_wt"]].data if "t_wt" in idx else None)
                if cur is not None:
                    anchors[layer_name] = float(cur)
        self._bit_anchor_wt = anchors

    def _enforce_bit_anneal(self):
        """期内位宽限速: 任何更新路径(含第三阶段解析解)把 d 推大后,
        这里统一把该层位宽顶回 >= 锚点 - bit_anneal_step."""
        step = getattr(self, "bit_anneal_step", None)
        if step is None:
            return
        anchors = self.__dict__.setdefault("_bit_anchor_wt", {})
        if not anchors:
            return
        for group in self.param_groups:
            if not group.get("is_prunable"):
                continue
            try:
                cache = self._param_cache(group)
            except (KeyError, TypeError):
                continue
            params = group["params"]
            for layer_name, idx in cache["layers"].items():
                i_d = idx.get("d_wt")
                if i_d is None or "qm_wt" not in idx:
                    continue
                anchor = anchors.get(layer_name)
                if anchor is None:
                    continue
                q_m_wt = params[idx["qm_wt"]].data
                t_quant_wt = params[idx["t_wt"]].data if "t_wt" in idx else None
                cur = self._bit_width_helper(
                    d_quant=params[i_d].data, q_m=q_m_wt, t_quant=t_quant_wt)
                if cur is None:
                    continue
                floor = max(float(anchor) - float(step), float(self.min_bit_wt))
                if float(cur) < floor:
                    d_floor = self._d_quant_helper(floor, q_m_wt, t_quant_wt)
                    if d_floor is None:
                        continue
                    if float(params[i_d].data) < float(d_floor):
                        params[i_d].data.copy_(d_floor)

    def step(self, loss=None, closure=None):
        """
        Core function.
        """

        if closure is not None:
            _ = closure()

        self.num_steps += 1
        self._snapshot_bit_anchors()
        self.compute_grad_variant()

        # 阶段切换日志: warmup/projection/joint/cooldown
        _phase = ("warmup" if self.num_steps <= self.start_projection_step
                  else "projection" if self.num_steps <= self.start_pruning_step
                  else "joint" if self.num_steps <= self.start_pruning_step + self.pruning_steps
                  else "cooldown")
        if getattr(self, "_last_phase", None) != _phase:
            self.logger.info(f"[DACO][PHASE] step={self.num_steps} phase={_phase} begin")
            self._last_phase = _phase

        # --- [DACO][FREEZE] cooldown 冻结 ---
        # 结构/位宽已定, gamma/decay/DGD 不该再算。根因见 docs/ANALYSIS_ACC_DROP.md 22:xx:
        # 最后一期 identify 之后 curr_pruning_period == pruning_periods, commit 的
        # "curr < pruning_periods" 判据恒假 -> active 永不清空 -> cooldown 每步照走
        # joint 分支(compute_gamma_d/d_quant/冗余衰减/DGD), 但这些组的 commit 永不发生。
        # 这里一次性清掉, 之后只走 finetune fast path。
        if (_phase == "cooldown" and not getattr(self, "_cooldown_frozen", False)
                and getattr(self, "freeze_cooldown", True)):
            self._cooldown_frozen = True
            _n_active = 0
            for _g in self.param_groups:
                if _g.get("is_prunable") and not _g.get("is_auxiliary"):
                    _n_active += len(_g["active_redundant_idxes"])
                    if getattr(self, "freeze_cooldown_commit", False):
                        _g["pruned_idxes"].extend(
                            _g["active_redundant_idxes"].copy()
                        )
                    _g["active_redundant_idxes"] = []
            self.logger.info(
                "[DACO][FREEZE] step=%d 进入 cooldown: 清空 %d 个 active 冗余组, "
                "gamma/decay/DGD 停用, 只做 finetune" % (self.num_steps, _n_active)
            )

        # Determine the bit range projection for weights
        if (
            self.num_steps >= self.start_projection_step
            and self.num_steps <= self.start_pruning_step + self.pruning_steps
            and self.projection_period_duration != 0  # 量化与剪枝可并行: joint 段内按 projection_period 降档
        ):
            if (
                self.num_steps - self.start_projection_step - 1
            ) % self.projection_period_duration == 0 and (
                self.num_steps - self.start_projection_step - 1
            ) != 0:
                # --- [DACO - RCAJS] 位宽自适应触发判断 ---
                # 当 φ_b > φ_b_threshold 时，触发一次额外 bit reduction
                bit_adaptive_triggered = self.rcajs.update_bit_adaptive(
                    self.bit_layers, max_bit=int(self.max_bit_wt),
                    allow_repeat=(getattr(self, "bit_schedule", "step") == "auto"),
                )
                if bit_adaptive_triggered:
                    if self._apply_bit_drop("opt_bit_adaptive"):
                        self.logger.info(
                            f"[DACO][RCAJS] projection bit_adaptive triggered: max_bit_wt={self.max_bit_wt}"
                        )
                elif getattr(self, "bit_schedule", "step") == "step":
                    # 原实现此处也减 bit_reduction 且没有 min_bit_wt 钳制: 于是 phi_b
                    # 阈值形同虚设(phi_b 从未越阈, 位宽仍每期 -1, 直到撞上下限)。
                    self._apply_bit_drop("opt_step")
                else:
                    # bit_schedule="auto": 不越阈就维持上限, 只有 phi_b 触发才降档
                    pass

        # Partition groups into important and redundant groups
        if (
            self.num_steps >= self.start_pruning_step
            and self.curr_pruning_period < self.pruning_periods
            and self.pruning_period_duration != 0
        ):
            if (
                self.num_steps - self.start_pruning_step - 1
            ) % self.pruning_period_duration == 0:
                self.logger.info(
                    f"[DACO][PRUNE] step={self.num_steps} period={self.curr_pruning_period} begin identify_redundant"
                )
                self.commit_redundant_idxes()
                self.compute_importance_scores()
                self.identify_redundant_groups()
                self.curr_pruning_period += 1

        # Second pass to update variables
        if self.pruning_period_duration != 0:
            t = (self.num_steps - self.start_pruning_step) % self.pruning_period_duration
        for group in self.param_groups:
            if not group["is_prunable"] or len(group["active_redundant_idxes"]) == 0:
                if self.num_steps <= self.start_projection_step:  # First stage
                    # self.logger.info(
                    #     f"Warmup stage: updating trainable parameters and quantization parameters using SGD. Step={self.num_steps}"
                    # )
                    self.gradient_descent_step(group)
                elif self.num_steps > self.start_pruning_step + self.pruning_steps:
                    if (
                        self.num_steps
                        == self.start_pruning_step + self.pruning_steps + 1
                    ):
                        bit_layer = self.get_bitwidth_dict(group)
                        self.bit_layers.update(bit_layer)
                    self.partial_projected_gradient_descent_step_fix(
                        group, self.bit_layers
                    )
                else:
                    self.partial_projected_gradient_descent_step_range_wt(group)
                    self.partial_projected_gradient_descent_step_range_act(group) # Uncomment this line if apply activation quantization
            elif (
                group["is_prunable"] and len(group["active_redundant_idxes"]) > 0
            ):  # Third stage
                # self.partial_projected_gradient_descent_step_range_act(group)
                # self.logger.info(
                #     f"Joint pruning and quantization stage. Step={self.num_steps}"
                # )
                decay_factor = self._get_diffusion_decay_factor()
                # 原条件 t==0 是死日志: t==0 恰好落在"上一期索引已 commit 清空、
                # 本期尚未 identify"的那一步, n_nonempty 恒为 0, 该分支进不去,
                # 于是 [DACO][DIFFUSION] 全程一条都不打。噪声其实一直在加。
                # 改为每个剪枝期首次进入时打一次。
                if (self.pruning_period_duration != 0
                        and getattr(self, "_diff_log_period", -1)
                        != self.curr_pruning_period):
                    self._diff_log_period = self.curr_pruning_period
                    self.logger.info(
                        f"[DACO][DIFFUSION] step={self.num_steps} decay={decay_factor:.4e} "
                        f"noise_init={self.diffusion_noise_init} noise_ratio={self.diffusion_noise_ratio} "
                        f"diffusion_steps={self.diffusion_steps}"
                    )
                if decay_factor > 1e-6:
                    # ratio 是"相对基准 0.5"的倍率(见 __init__): 0.5 等价 1.0x, 保持历史量级
                    _noise_mult = float(getattr(self, "diffusion_noise_ratio", 0.5) or 0.0) / 0.5
                    for p_name, p in zip(group["p_names"], group["params"]):
                        if p.grad is None: continue

                        # A. 区分学习率: 量化参数用 lr_quant, 权重用 lr
                        if "t_quant" in p_name or "q_m_wt" in p_name:
                            current_lr = group["lr_quant"]

                            noise_scale = self.diffusion_noise_init * float(p.data.std().clamp(min=1e-8)) * decay_factor * 0.1 * _noise_mult
                        elif "d_quant" in p_name:
                            # d_quant 是后面解析解算出来的，加噪会被覆盖，所以跳过
                            continue
                        else:
                            # 普通权重
                            current_lr = group["lr"]
                            noise_scale = self.diffusion_noise_init * float(p.data.std().clamp(min=1e-8)) * decay_factor * _noise_mult

                        # B. 注入噪声
                        if noise_scale > 1e-9:
                            noise = torch.randn_like(p.data) * noise_scale
                            p.data.add_(noise)

                # Add stochastic gradient term for quantization params (d_quant excluded)
                for p_name, p, p_transform in zip(
                    group["p_names"], group["params"], group["p_transform"]
                ):
                    if p_name not in group["grad_variant"]:
                        continue
                    if "t_quant_wt" in p_name or "q_m_wt" in p_name:
                        p.data.add_(
                            group["grad_variant"][p_name], alpha=-group["lr_quant"]
                        )

                # 量化参数边界守卫(q_m 非负/量程贴权重量级, t 限幅); 默认关
                self._guard_qparams(group)

                # Identify redundant idxes
                active_redundant_idxes = group["active_redundant_idxes"]

                # Compute forget rate (gamma) and quant step size (d)
                gamma, d_quant = self.compute_gamma_d(
                    group, active_redundant_idxes, [self.min_bit_wt, self.max_bit_wt]
                )
                self.gamma, self.d_quant = gamma, d_quant
                if self.pruning_period_duration != 0 and (self.num_steps % 20 == 0 or t == 0):
                    self._log_redundant_norm(group, t)
                if (self.pruning_period_duration != 0 and t == 0
                        and _log_on("gamma")):
                    self.logger.info(
                        f"[DACO][GAMMA] step={self.num_steps} gamma={gamma:.4e} d_quant={d_quant:.4e} "
                        f"max_bit_wt={self.max_bit_wt} min_bit_wt={self.min_bit_wt}"
                    )

                # Update quant step size d
                for i, (p_name, p_transform) in enumerate(
                    zip(group["p_names"], group["p_transform"])
                ):
                    if "d_quant_wt" in p_name:
                        with torch.no_grad():
                            group["params"][i].copy_(d_quant)

                # 【性能】d_quant 栅格与具体参数无关: 原实现放在逐参数循环里, 每个参数都
                # 重新扫一遍 group 参数并 .item() 一次(约 20+ 次 GPU 强制同步/步)。
                # 提到循环外算一次, 取值完全相同(d_quant_wt 在本循环内不会被改写)。
                _dq_group = None
                for _n2, _p2 in zip(group["p_names"], group["params"]):
                    if "d_quant_wt" in _n2:
                        _v2 = _p2.detach().abs().flatten()
                        if _v2.numel() > 0:
                            _dq_group = float(_v2.mean().item())
                            if _dq_group <= 0:
                                _dq_group = None
                        break

                for p_name, p, p_transform in zip(
                    group["p_names"], group["params"], group["p_transform"]
                ):
                    if p_name not in group["grad_variant"]:
                        continue

                    # 【修复】group 维度不在参数 dim0: p_transform==TRANSPOSE 时
                    # tensor_transformation 走 permute(1,0,...), group 维是参数的 dim1
                    # (conv 是输入通道, fc 是 dim1)。原来直接 p.data[idx] 打在 dim0 上,
                    # γ 衰减打偏, 冗余组幅度不变(period 末 ratio≈1), commit 又按正确
                    # 语义置零 -> 等价硬切。这里统一转到 group 语义的视图再操作。
                    _transposed = (p_transform == TensorTransform.TRANSPOSE and p.dim() >= 2)
                    _w = p.data.transpose(0, 1) if _transposed else p.data
                    _dbg_on = (_log_on("decay")
                               and self.pruning_period_duration != 0
                               and self.num_steps % 20 == 0
                               and p_transform != TensorTransform.NO_PRUNE
                               and len(active_redundant_idxes) > 0)
                    if _dbg_on:
                        _pre = _w[active_redundant_idxes].abs().mean().item()

                    # 冗余通道正在被移除, 先掐掉它的梯度, 否则 GD 每步把 w 拉回
                    if (p_transform != TensorTransform.NO_PRUNE
                            and len(active_redundant_idxes) > 0):
                        _gv = group["grad_variant"][p_name]
                        if _gv is not None and _gv.dim() >= 1:
                            try:
                                _gv_t = _gv.transpose(0, 1) if _transposed else _gv
                                _gv_t[active_redundant_idxes] = 0
                            except IndexError:
                                pass

                    # 【性能】栅格已在 group 级算好, 这里只取用
                    _dq = _dq_group
                    # Add redundant info removal term
                    is_quantize, quantize_weight = self.quantize_weight(group, p_name)
                    # 【修复】衰减集合必须单调累积: active 集合每 identify 间隔(20 步)就会
                    # 换一批, 只在当期集合上衰减等于每批最多衰减 20 步, 累积乘积≈0.95,
                    # 到期末冗余组幅度几乎不减 -> 等价于期末硬切。这里把曾经冗余过的组
                    # 全部记住, 每步一起衰减, 才能形成真正的"摊开到 step"的软化。
                    _decay_idx = None
                    if (p_transform != TensorTransform.NO_PRUNE
                            and len(active_redundant_idxes) > 0):
                        _dt = self.__dict__.setdefault("_decay_track", {})
                        _set = _dt.setdefault(p_name, set())
                        _set.update(int(i) for i in active_redundant_idxes)
                        # 【性能】集合单调累积, 用长度做指纹缓存 idx tensor: 省掉每步
                        # sorted()+torch.tensor()+H2D(每步每参数一次)。
                        _dic = self.__dict__.setdefault("_decay_idx_cache", {})
                        _hit = _dic.get(p_name)
                        if _hit is not None and _hit[0] == len(_set):
                            _decay_idx = _hit[1]
                        else:
                            _decay_idx = torch.tensor(sorted(_set),
                                                      device=p.device, dtype=torch.long)
                            _dic[p_name] = (len(_set), _decay_idx)
                    if p_transform != TensorTransform.NO_PRUNE and _decay_idx is not None:
                        if is_quantize and quantize_weight is not None:
                            _qw = (quantize_weight.data.transpose(0, 1)
                                   if _transposed else quantize_weight.data)
                            _step = gamma * _qw[_decay_idx].abs()
                            if _dq is not None:
                                _step = torch.clamp(_step, min=_dq)
                            _w[_decay_idx] = (_w[_decay_idx]
                                             - _qw[_decay_idx].sign() * _step)
                        else:
                            _w[_decay_idx] = (1.0 - gamma) * _w[_decay_idx]
                    if _dbg_on:
                        _dec = _w[active_redundant_idxes].abs().mean().item()
                        self.logger.info(
                            f"[DACO][DECAY] step={self.num_steps} param={p_name} "
                            f"gamma={gamma:.3e} pre={_pre:.4e} post_decay={_dec:.4e} "
                            f"decay_ratio={_dec / max(_pre, 1e-12):.4e}"
                        )


                    # --- [DACO - DGD] 重要组量化蒸馏引导 (论文 Eq.12) ---
                    important_idxes = group["important_idxes"]
                    if (p_transform != TensorTransform.NO_PRUNE
                            and len(important_idxes) > 0
                            and is_quantize and quantize_weight is not None):
                        gamma_guided = gamma * 0.5
                        _qw_i = (quantize_weight.data.transpose(0, 1)
                                 if _transposed else quantize_weight.data)
                        quant_residual = _w[important_idxes] - _qw_i[important_idxes]
                        residual_norm = torch.norm(quant_residual, p=2)
                        # 【性能】原 min(1.0, 1.0/(residual_norm.item()+1e-6)) 每步每参数
                        # 一次强制同步; 改张量 clamp, 语义等价, 仅标量精度由 float64 变
                        # float32(相对差异 ~1e-7, 不改变判据与更新方向)。
                        safety_margin = torch.clamp(
                            1.0 / (residual_norm + 1e-6), max=1.0
                        )
                        _w[important_idxes] -= (
                            gamma_guided * safety_margin * quant_residual
                        )

                    # Add stochastic gradient term for non-quantization parameters
                    if (
                        "d_quant" not in p_name
                        and "t_quant" not in p_name
                        and "q_m" not in p_name
                    ):
                        p.data.add_(group["grad_variant"][p_name], alpha=-group["lr"])
                        if _dbg_on:
                            _gd = _w[active_redundant_idxes].abs().mean().item()
                            self.logger.info(
                                f"[DACO][DECAY] step={self.num_steps} param={p_name} "
                                f"post_gd={_gd:.4e} gd_ratio={_gd / max(_dec, 1e-12):.4e} "
                                f"net_ratio={_gd / max(_pre, 1e-12):.4e}"
                            )

                    # Tackle auxiliary params
                    for ng_id, offset in group["auxiliary_ngs"]:
                        active_redundant_aux_idxes = [
                            i + offset for i in active_redundant_idxes
                        ]
                        for aux_p in self.auxiliary_param_groups[ng_id]["params"]:
                            if aux_p.grad is None:
                                continue
                            aux_p.data[active_redundant_aux_idxes, ...] *= (
                                self.pruning_period_duration - t - 1.0
                            ) / (self.pruning_period_duration - t)

            self.fix_pruned_groups_as_zeros(group)

        if self.pruning_period_duration != 0:
            # cooldown 段必须结构冻结: 识别阶段(L1366)已按 curr_pruning_period < pruning_periods
            # 拦住了, 但 commit 处原先没有同样保护 -> 冷却期每期仍会把剩余的
            # active_redundant 逐个 commit 掉, "压缩完只做 finetune"不成立。
            if (self.num_steps >= self.start_pruning_step
                    and self.curr_pruning_period < self.pruning_periods
                    and t == self.pruning_period_duration - 1):
                self.commit_redundant_idxes()

        # 位宽逐步逼近的统一守卫: 放在所有更新路径之后, 覆盖第三阶段解析解那条路
        self._enforce_bit_anneal()

    def restore_pruned_idxes_from_global(self, global_list):
        """resume: 全局剪枝账本 -> 每组的 pruned_idxes(并立刻置零)。

        背景: __init__ 里 group["pruned_idxes"] 是新建的空表, resume 只恢复了
        全局的 self.pruned_group_idxes。而每步 fix_pruned_groups_as_zeros 只看
        逐组表, 于是续跑臂里"续跑前已剪"的通道不再被压回零, 会随训练慢慢漂走。
        实测(2026-11-25): 连续跑 账本-实测 恒 +0.0067, 而 fork 臂 6 期内从
        +0.04 涨到 +0.18(f61_half 实测 0.1696->0.0424)。
        """
        _gl = set(int(x) for x in (global_list or []))
        n = 0
        # 【Bug Fix 15:56】global_start_idx / global_idxes 是在
        # get_global_importance_scores() 里才赋值的, 而 resume 发生在第一次
        # 重要性计算之前 —— 那时这两个键还不存在, 旧版取到空表 -> 恢复 0 个通道
        # (实测 16:02 那轮打印"重建: 0 个通道", 等于没修)。这里按与
        # get_global_importance_scores 完全一致的顺序(同一过滤条件)自己累加偏移。
        _off = 0
        for group in self.param_groups:
            if not (group["is_prunable"] and not group["is_auxiliary"]):
                continue
            import numpy as _np
            group["global_start_idx"] = _off
            group["global_idxes"] = _np.arange(_off, _off + int(group["num_groups"]))
            _off += int(group["num_groups"])
        for group in self.param_groups:
            if not (group["is_prunable"] and not group["is_auxiliary"]):
                continue
            g_start = int(group["global_start_idx"])
            gi = set(int(i) for i in group["global_idxes"])
            idxes = sorted({i - g_start for i in gi & _gl})
            n_g = int(group.get("num_groups", 0) or 0)
            idxes = [i for i in idxes if 0 <= i < n_g]
            if not idxes:
                continue
            group["pruned_idxes"] = idxes
            group["active_redundant_idxes"] = []
            _pr = set(idxes)
            group["important_idxes"] = [i for i in range(n_g) if i not in _pr]
            group["importance_scores"].clear()
            self.fix_pruned_groups_as_zeros(group)
            n += len(idxes)
        return n

    def compute_metrics(self):
        """Compute optimizer metrics, skipping quantization parameters."""
        self.opt_metrics.norm_params = 0.0
        self.opt_metrics.norm_important_groups = 0.0
        self.opt_metrics.norm_redundant_groups = 0.0
        self.opt_metrics.num_zero_groups = 0
        self.opt_metrics.num_important_groups = 0
        self.opt_metrics.num_redundant_groups = 0

        for group in self.param_groups:
            if not (group["is_prunable"] and not group["is_auxiliary"]):
                continue

            norm_group = None
            import_idxes = group["important_idxes"]
            redund_idxes = group["active_redundant_idxes"] + group["pruned_idxes"]

            for param, p_transform in zip(group["params"], group["p_transform"]):
                if p_transform == TensorTransform.NO_PRUNE:
                    continue
                param_transform = tensor_transformation_param_group(param.data, p_transform, group)
                if norm_group == None:
                    norm_group = torch.norm(param_transform, dim=1) ** 2
                else:
                    norm_group += torch.norm(param_transform, dim=1) ** 2

            if norm_group is not None:  # Only process if we have valid parameters
                norm_group = torch.sqrt(norm_group)
                self.opt_metrics.num_zero_groups += torch.sum(norm_group == 0).item()
                self.opt_metrics.norm_params += torch.sum(norm_group).item()
                self.opt_metrics.norm_important_groups += torch.sum(
                    norm_group[import_idxes]
                ).item()
                self.opt_metrics.norm_redundant_groups += torch.sum(
                    norm_group[redund_idxes]
                ).item()
                self.opt_metrics.num_important_groups += len(import_idxes)
                self.opt_metrics.num_redundant_groups += len(redund_idxes)

        self.opt_metrics.group_sparsity = self.opt_metrics.num_zero_groups / float(
            self.total_num_groups + self.safe_guard
        )

        return self.opt_metrics

    def state_dict(self, debug=False):
        """
        Return a state_dict of the optimizer for restore.
        """
        parent_state = super().state_dict() # includes param_gropups, param_data, and optimizer-specific state
        self.logger.debug(f"Parent state_dict keys: {parent_state.keys()}")
        # Add GETA quantization state
        state_dict = {"param_groups": self.param_groups}
        state_dict.update(parent_state)
        state_dict.update({
            'num_steps': self.num_steps,
            'curr_pruning_period': self.curr_pruning_period, 
            'start_pruning_step': self.start_pruning_step,
            'pruning_periods': self.pruning_periods,
            'pruning_steps': self.pruning_steps,
            'start_projection_step': self.start_projection_step,
            'projection_periods': self.projection_periods,
            'projection_steps': self.projection_steps,
            'pruning_period_duration': self.pruning_period_duration,
            'bit_layers': self.bit_layers,
            'projection_period_duration': self.projection_period_duration,
            'min_bit_wt': self.min_bit_wt,
            'max_bit_wt': self.max_bit_wt,
            'min_bit_act': self.min_bit_act,
            'max_bit_act': self.max_bit_act,
            'bit_reduction': self.bit_reduction,
            'pruned_group_indices': self.pruned_group_idxes,
        })
        self.logger.debug(f"Final state_dict keys: {state_dict.keys()}")
        return state_dict

    # def load_state_dict(self, state_dict):
    #     """Loads the optimizer state.

    #     Args:
    #         state_dict (dict): Optimizer state dictionary containing:
    #             - param_groups: List of parameter group dictionaries
    #             - parameter data and gradients
    #             - optimizer-specific state

    #     Raises:
    #         ValueError: If state_dict missing required data, contains invalid structure,
    #             or parameters don't match current model

    #     Note:
    #         Each parameter group must contain a 'param_data' field with parameter
    #         name, data and optional gradient information. Parameter shapes must match
    #         between saved state and current model.
    #     """
    #     if "param_groups" not in state_dict:
    #         raise ValueError("Missing param_groups in state_dict")
    #     saved_groups = state_dict["param_groups"]

    #     if "num_steps" not in state_dict:
    #         raise ValueError("Missing num_steps in state_dict")
    #     self.num_steps = state_dict["num_steps"]

    #     # First, collect all parameters from saved state
    #     saved_params = {}
    #     for i, group in enumerate(saved_groups):
    #         if "param_data" not in group:
    #             raise ValueError(
    #                 f"Parameter group {i} is missing required 'param_data' field"
    #             )
    #         for param_info in group["param_data"]:
    #             if not isinstance(param_info, dict) or "name" not in param_info:
    #                 raise ValueError(
    #                     "Invalid parameter info structure in saved state, check checkpoint format"
    #                 )
    #             name = param_info["name"]
    #             if name in saved_params:
    #                 raise ValueError(
    #                     f"Duplicate parameter name '{name}' in saved state"
    #                 )
    #             saved_params[name] = param_info

    #     # Update current groups
    #     for current_group, saved_group in zip(self.param_groups, saved_groups):
    #         # Update non-parameter attributes
    #         for key in saved_group:
    #             if key not in ["params", "param_data"]:
    #                 current_group[key] = saved_group[key]

    #         # Handle parameters
    #         for current_p_name, current_param in zip(
    #             current_group["p_names"], current_group["params"]
    #         ):
    #             if current_p_name not in saved_params:
    #                 raise ValueError(
    #                     f"Parameter '{current_p_name}' not found in saved state"
    #                 )

    #             saved_param_info = saved_params[current_p_name]
    #             if "data" not in saved_param_info:
    #                 raise ValueError(f"No data found for parameter '{current_p_name}'")

    #             saved_data = saved_param_info["data"]

    #             if current_param is None:
    #                 raise ValueError(f"Current parameter '{current_p_name}' is None")
    #             if saved_data is None:
    #                 raise ValueError(
    #                     f"Saved data for parameter '{current_p_name}' is None"
    #                 )

    #             # Verify shapes match
    #             if saved_data.shape != current_param.data.shape:
    #                 raise ValueError(
    #                     f"Shape mismatch for parameter '{current_p_name}': "
    #                     f"saved={saved_data.shape}, current={current_param.data.shape}"
    #                 )
    #             # Copy data
    #             current_param.data.copy_(saved_data.to(current_param.device))
    #             if "requires_grad" in saved_param_info:
    #                 current_param.requires_grad = saved_param_info["requires_grad"]

    #             # Copy gradient if it exists
    #             if "grad_variant" in saved_param_info:
    #                 grad_data = saved_param_info["grad_variant"]
    #                 if grad_data.shape != current_param.data.shape:
    #                     raise ValueError(
    #                         f"Gradient shape mismatch for '{current_p_name}': "
    #                         f"saved={grad_data.shape}, param={current_param.data.shape}"
    #                     )
    #                 if "grad_variant" not in current_group:
    #                     current_group["grad_variant"] = {}
    #                 grad_data = grad_data.to(current_param.device)
    #                 if current_p_name in current_group["grad_variant"]:
    #                     current_group["grad_variant"][current_p_name].copy_(grad_data)
    #                 else:
    #                     current_group["grad_variant"][current_p_name] = grad_data

    #     # Rebuild auxiliary param groups
    #     self.auxiliary_param_groups = {
    #         group["id"]: group
    #         for group in self.param_groups
    #         if group.get("is_auxiliary", False)
    #     }

    #     del state_dict
    def load_state_dict(self, state_dict):
        import copy

        for attr_name in state_dict:
            if attr_name != "param_groups":
                setattr(self, attr_name, state_dict[attr_name])
            else:
                prev_param_groups = state_dict[attr_name]
                for param_group in self.param_groups:
                    prev_param_group = next(
                        (_g for _g in prev_param_groups if param_group["id"] == _g["id"]),
                        None,
                    )
                    if prev_param_group is None:
                        raise Warning(f"Param group {param_group['id']} not found in previous state_dict.")
                        continue
                    for param_group_attr_name in prev_param_group:
                        if param_group_attr_name == "params":
                            for p_name, param, prev_p_name, prev_param in zip(
                                param_group["p_names"],
                                param_group["params"], 
                                prev_param_group["p_names"],
                                prev_param_group["params"],
                            ):
                                if p_name == prev_p_name:
                                    param.data.copy_(prev_param.data)
                                    if prev_param.grad is not None:
                                        param.grad.copy_(prev_param.grad)
                                else:
                                    print(f"\tParam {p_name} not found in previous state_dict.")
                        else:
                            param_group[param_group_attr_name] = copy.deepcopy(
                                prev_param_group[param_group_attr_name]
                            )

        self.auxiliary_param_groups = {
            group["id"]: group
            for group in self.param_groups
            if group.get("is_auxiliary", False)
        }

        del state_dict

    def create_checkpoint(self, model, epoch, loss):
        """Creates a standardized checkpoint dictionary.

        Returns:
            dict: A checkpoint containing model and optimizer state, plus metadata.
        """
        return {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": self.state_dict(),  # Contains num_steps
            "epoch": epoch,
            "loss": loss,
        }
