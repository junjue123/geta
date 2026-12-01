"""第3章 decision 层: 决策损失按 mode 收成可替换的两个类。

接口契约(与 feature/weight 一致, 编排留在 runtime):
    term.compute(rt, X, y, clean_logits) -> (loss_or_None, stats: dict)
      rt     —— DistillRuntime 本体, 供 term 读 pool / step / ref_on / _sparsity /
                _gate_scale / _warn_once / log 等运行时状态;
      stats  —— 日志键必须与历史逐字符一致(emit_diag 与 DISTILL 行都按这些键取值)。

'pg'          —— GRPO 组内优势: 组内 reward(正确性 / 教师一致 / 干净视图一致 / KL)
                 拼 R, 再按 advantage.mode 出优势, 加权 logp 得 dec。
'soft_distill'—— 视图温度 KL: 组内每个视图都向干净视图(或历史教师)的分布对齐,
                 不经过 reward, 也不看名次。
两段共用同一公共前向: G 个视图在 batch 维拼成一份, 一次前向再按 G 切分
(逐视图前向要保留 G 张图, 实测 joint 单步 1.95s)。

显式写错的 mode 直接抛 RuntimeError, 不再静默退化成 pg。
"""

import torch
import torch.nn.functional as F

from .primitives import _bn_eval, _group_zscore, _hybrid_adv, _logits, _ranked_reward
from .views import make_views, view_diversity


class DecisionTerm:
    mode = None

    def compute(self, rt, X, y, clean_logits):
        raise NotImplementedError


class PGDecisionTerm(DecisionTerm):
    mode = "pg"

    def compute(self, rt, X, y, clean_logits):
        d = rt.cfg["decision"]
        rw = d["reward"]
        views = make_views(X, d["augment_modes"], d["severity"],
                           group_size=int(d["group_size"]), seed=rt.step)
        if len(views) < 2:
            rt._warn_once("no_aug",
                            "augment_modes 只有 identity, 组内无差异 -> 决策层损失跳过")
            return None, {}

        clean_pred = clean_logits.argmax(1).detach()
        # P1 优化: G 个视图在 batch 维拼成一份, 一次前向一次反传后再按 G 切分。
        # 之前逐视图前向要保留 G 张独立的前向图, 实测 joint 单步 1.95s(warmup 是
        # 0.17s); 拼 batch 后图数从 ~10 降到 2, 是这笔开销的主要来源。
        batch = X.size(0)
        G = len(views)
        xs = torch.cat([v for _, v in views], dim=0)         # [G*B, C, H, W]
        with _bn_eval(rt.model, str(d.get("view_bn", "eval"))):
            out_all = _logits(rt.model(xs)).view(G, batch, -1)
        # KL reward 需要 cf 的 logits(不只 argmax), 前向条件放宽:
        # teacher_agreement>0 或 teacher_kl>0 任一成立且 cf 可用。
        _kl_w = float(rw.get("teacher_kl", 0.0))
        _kl_T = float(rw.get("kl_temp", 2.0))
        _need_cf = (rw["teacher_agreement"] > 0 or _kl_w > 0) and rt.pool.has_cf
        cf_logits = None
        if _need_cf:
            with torch.no_grad():
                _cf_out = _logits(rt.pool.cf(xs)).view(G, batch, -1)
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
        logps_pred = []
        # M2 / ConsistRoll(arXiv 2606.29812): 一致性奖励必须是"同判 ∧ 两边都判对"的合取。
        # plain 口径下 1[与干净视图同判] 在"干净视图也错"时会白送奖励,
        # 于是"一致地错"构成退化最优; conjunctive 把这一支门控掉。
        conj_consistency = str(rw.get("consistency_mode", "plain")) == "conjunctive"
        conj_teacher = str(rw.get("teacher_agreement_mode", "plain")) == "conjunctive"
        clean_right = (clean_pred == y)
        for gi in range(G):
            out_s = out_all[gi]
            pred_s = out_s.argmax(1)
            # B12(12-02 审计): 同一次 log_softmax 取两个目标位:
            #   logps      —— 真类 log p(y), dec_target=label 的历史口径
            #   logps_pred —— 视图自己预测的类 log p(pred), 策略梯度的正确口径
            _ls = F.log_softmax(out_s, dim=1)
            logps.append(_ls.gather(1, y.view(-1, 1)).squeeze(1))
            logps_pred.append(_ls.gather(1, pred_s.view(-1, 1)).squeeze(1))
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
            std = R.std(dim=1, keepdim=True)
            # fixed/hybrid 在退化组刻意用固定参考点产生非零 advantage；
            # 此时 R.std=0，继续除以 1e-6 会把优势放大百万倍。
            if adv_mode in ("fixed_ref", "hybrid_ref"):
                std = torch.where(std > 1e-6, std, torch.ones_like(std))
            adv = adv / (std + 1e-6)
        # 232: 对错混合组掩码。全对/全错组在正确性维度上无信息; 若还按 margin 大小给梯度,
        # 模型被推着"更自信"而非"更对"(v168/v169 末期训练集 acc 0.8851->0.8502 为证)。
        _mixed = ((C.min(dim=1).values <= 0.5) & (C.max(dim=1).values >= 0.5)).float()
        if bool(d["advantage"].get("boundary_only", False)):
            adv = adv * _mixed.unsqueeze(1)

        LP = torch.stack(logps, dim=1)                      # [B, G] 真类 log p(y)
        if str(d.get("dec_target", "label")) == "pred":
            # B12(12-02 审计): 判对时 p(pred)==p(y) 逐位相同, 只有判错的视图不同。
            # 参考点/hybrid 下负优势压 p(y) 会在难样本上放大错误; p(pred) 变成
            # "压低错误类的概率", 与策略梯度推导一致。
            LP = torch.stack(logps_pred, dim=1)
        if adv_mode == "positive":
            # §23 的最终形式: 只对正优势项加权, 等价于 -\frac1{|P|}\sum (A_i)_+\log p
            w = F.relu(adv)
            # 4.3 审计: correctness_mode=binary 且只有 correctness 一路时,
            # relu(adv) 对同组所有"判对"视图的权重恒等于 (1-组内均值),
            # 优势只剩"对/错"两档, 等于等权 -> 与"哪支教师更自信"无关。
            # 只提示不改行为(能跑, 但分辨率低); 要细粒度请设 margin(默认)。
            if (_cmode == "binary" and not decouple
                    and T is None and K is None and KLm is None):
                rt._warn_once("binary_adv_equal",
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
        if adv_mode in ("fixed_ref", "hybrid_ref") and rt.step % 50 == 0:
            _ap = float(stats["adv_pos"])
            if _ap < 0.5:
                rt._adv_neg_streak += 1
            else:
                rt._adv_neg_streak = 0
            if rt._adv_neg_streak >= 3:
                if str(d.get("dec_target", "label")) == "pred":
                    # dec_target=pred: 负优势作用在错误类的 log p, 是正确语义, 只报量不报警
                    rt.log("DISTILL",
                             "[INFO] adv_pos 连续 %d 个采样点 <0.5 (当前 %.4f): "
                             % (rt._adv_neg_streak, _ap)
                             + "dec_target=pred, 负优势压低的是错误类概率, 不损真类")
                else:
                    rt.log("DISTILL",
                             "[WARN] adv_pos 连续 %d 个采样点 <0.5 (当前 %.4f): "
                             % (rt._adv_neg_streak, _ap)
                             + "优势已大面积转负, 最小化 dec 正在压低正确类概率; "
                               "建议 advantage.mode 切 hybrid_ref 或 dec_target: pred")
        if rw_mode == "ranked":
            # 排到第一的视图本身判对了吗(排序质量, 不是最终精度)
            _ti = rank_score.argmax(dim=1).view(-1, 1)
            stats["top1_acc"] = float(C.gather(1, _ti).mean())

        _rk_cfg = rt.cfg["decision"]["ref_kl"]
        beta = float(_rk_cfg["beta"])
        # beta_sched=spars_gate: 压缩深度达标(spars>=spars_on)后才开锚。
        # 依据 V19-V15 逐期差(+0.33/+0.17/-0.29/-0.43/-0.64/-0.82): 锚的价值在"分布回归之后",
        # 不在剪枝最猛时。默认 none -> 与旧版一致。
        if str(_rk_cfg.get("beta_sched", "none") or "none").lower() == "spars_gate":
            _on = float(_rk_cfg.get("spars_on", 0.25) or 0.25)
            _sp = rt._sparsity
            if _sp is None or float(_sp) < _on:
                beta = 0.0
        if rt.ref_on and rt._ref_mode not in ("gap", "sample_w") and beta > 0:
            t = rt.pool.primary_hist()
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
        gate = rt._gate_scale()
        if gate != 1.0:
            dec = dec * gate
            stats["gate"] = gate
            stats["gate_spars"] = -1.0 if rt._sparsity is None else float(rt._sparsity)
        return dec, stats


class SoftDistillDecisionTerm(DecisionTerm):
    mode = "soft_distill"

    def compute(self, rt, X, y, clean_logits):
        d = rt.cfg["decision"]
        # soft_distill 自带独立降频闸: 跳过时只跳过本项(返回 None, {}),
        # 与 decision.every_steps 互不影响。
        _sd = d.get("soft_distill") or {}
        _every = max(1, int(_sd.get("every_steps", 1) or 1))
        if _every > 1 and (int(rt.step) % _every != 0):
            return None, {}
        views = make_views(X, d["augment_modes"], d["severity"],
                           group_size=int(d["group_size"]), seed=rt.step)
        if len(views) < 2:
            rt._warn_once("no_aug",
                            "augment_modes 只有 identity, 组内无差异 -> 决策层损失跳过")
            return None, {}

        clean_pred = clean_logits.argmax(1).detach()
        # P1 优化: G 个视图在 batch 维拼成一份, 一次前向一次反传后再按 G 切分。
        # 之前逐视图前向要保留 G 张独立的前向图, 实测 joint 单步 1.95s(warmup 是
        # 0.17s); 拼 batch 后图数从 ~10 降到 2, 是这笔开销的主要来源。
        batch = X.size(0)
        G = len(views)
        xs = torch.cat([v for _, v in views], dim=0)         # [G*B, C, H, W]
        with _bn_eval(rt.model, str(d.get("view_bn", "eval"))):
            out_all = _logits(rt.model(xs)).view(G, batch, -1)
        # 教师 = 干净视图(views[0] 恒为 identity)在同一 BN 模式下的分布。
        # 用 out_all[0] 而不是 clean_logits: clean_logits 是训练模式 BN 的,
        # 两者混用会把"BN 模式差"当成增强偏移一路拉。
        _sd = d.get("soft_distill") or {}
        T = float(_sd.get("temp", 2.0))
        _tmode = str(_sd.get("teacher", "self"))
        if _tmode == "hist" and rt.pool.has_hist:
            # 历史教师(压缩前的 FP32 ep100)在同一视图上给目标: 断开"自己教自己"。
            with torch.no_grad():
                _tmodel = rt.pool.primary_hist()
                _t_logits, _tf = rt._teacher_forward(_tmodel, xs[:batch])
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


DECISION_TERMS = {"pg": PGDecisionTerm, "soft_distill": SoftDistillDecisionTerm}


def get_decision_term(mode):
    key = str(mode or "pg")
    try:
        return DECISION_TERMS[key]()
    except KeyError:
        raise RuntimeError("未知 decision.mode=%r; 可选 %s"
                           % (mode, sorted(DECISION_TERMS)))


def list_decision_terms():
    return sorted(DECISION_TERMS)
