"""第3章: 教师池(T_hist / T_cf)。

两类教师的分工是固定的, 不要混用:
  T_hist —— 压缩轨迹上"还比较可靠"的历史快照(热身前段)。负责软标签、
            特征锚、ref 位。它可靠, 所以可以做"标准答案"。
  T_cf   —— 当前模型的冻结影子副本。它**不可靠**(和学生在同一压缩点上),
            所以只做逐视图的密集认可度奖励, 不做软标签、不做特征锚。

设计约束(踩过的坑):
  - 教师必须整份 eval + requires_grad=False, 否则 BN 的 running stats 会被
    学生的 batch 污染, 且反传会把梯度灌进教师参数。
  - checkpoint 可能是续训格式 {'model':...} 也可能是最终格式
    {'model_state_dict':...}, 两种都要能吃。加载后要核对 key 是否对得上,
    对不上直接报错而不是静默半加载。
"""

import copy
import glob
import os
import random
import re

import torch
import torch.nn.functional as F


_CKPT_EP = re.compile(r"_ep(\d+)\.pt$")


def discover_hist_candidates(out_dir, model_name, mode,
                             prefix_mode=None, max_epoch=None):
    """扫描 {out}/checkpoints 下按 epoch 命名的快照, 返回 [(epoch, path), ...]。

    prefix_mode 默认跟当前 run 一致; 跨目录取教师时(例如用 warmup_100 里的
    baseline 快照当教师)需要显式给。
    """
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    pat = os.path.join(ckpt_dir, f"{model_name}_{prefix_mode or mode}_ep*.pt")
    out = []
    for p in glob.glob(pat):
        m = _CKPT_EP.search(os.path.basename(p))
        if m:
            ep = int(m.group(1))
            if max_epoch is not None and ep > max_epoch:
                continue
            out.append((ep, p))
    return sorted(out)


def _extract_state(obj):
    """兼容三种保存格式, 返回纯 model state dict。"""
    if isinstance(obj, dict):
        for k in ("model", "model_state_dict", "state_dict"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        # 本身就是 state dict(键里带 "." 或以 weight/bias 结尾)
        if any("." in str(k) for k in obj.keys()):
            return obj
    raise ValueError("checkpoint 里找不到模型权重(model / model_state_dict)")


def load_teacher(model_factory, path, device):
    """用 model_factory 新建一份模型, 灌入 ckpt 权重, 冻结后返回。

    ckpt 是量化模型还是全精度模型要按内容判断: 热身阶段(现在默认全精度)产出的权重里
    没有 d_quant/q_m 这些键, 灌进量化模型会当成"缺派生量"被静默忽略, 等于教师没加载。
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = _extract_state(ckpt)
    needs_quant = any("d_quant" in k for k in sd)
    try:
        teacher = model_factory(quantize=needs_quant)
    except TypeError:                       # 老签名(不接受 quantize 关键字)
        teacher = model_factory()
    teacher.to(device)
    missing, unexpected = teacher.load_state_dict(sd, strict=False)
    # 量化模型的 state dict 里带 d_quant_wt/t_quant_wt 这类派生量, 缺几个不算错;
    # 但原生参数缺了就是加载错了, 必须报出来。
    fatal = [k for k in missing if "quant" not in k and "scale" not in k]
    if fatal:
        raise RuntimeError(f"{os.path.basename(path)} 加载失败, 缺关键参数: {fatal[:6]}")
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


@torch.no_grad()
def quick_acc(model, loader, device, max_batches=None):
    """教师准入用的快速精度。只跑验证集, 不进梯度, 一次性开销。"""
    if loader is None:
        return None
    was_training = model.training
    model.eval()
    c = n = 0
    for i, (X, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        X, y = X.to(device), y.to(device)
        c += (model(X).argmax(1) == y).sum().item()
        n += y.numel()
    if was_training:
        model.train()
    return c / max(n, 1)


class TeacherPool:
    """按开关组装教师集合; 缺资源时降级并记录原因, 不静默。"""

    def __init__(self, cfg, model, out_dir, model_name, mode, device,
                 model_factory, log=None, val_loader=None, bn_reset=None):
        self.cfg = cfg
        self.device = device
        # 教师 ckpt 载入后的 BN 重估回调(由 train.py 传入, 用无增强 loader)。
        # 压缩中途快照里 BN 的 running stats 是"上一次前向"的值, 直接 eval 会
        # 严重低估精度: 实测 121 期主链 ep22 训练日志 val 0.8844, 直接 quick_acc
        # 只有 0.8029, 于是准入判据把它当弱教师拒掉 -> 教师池永远只有 1 个。
        self.bn_reset = bn_reset
        self._bn_recalib_on = True
        self.model = model      # 学生; 准入判据要拿它当参照(此前漏赋值, 准入一开就 AttributeError)
        self.hist = []          # [(epoch, model)]
        self.cf = None
        self.ema = None         # F7: step 级 EMA 教师(替代 nearest 位)
        self._ema_cfg = dict(((cfg.get("teacher") or {}).get("hist") or {}).get("ema") or {})
        self._ema_on = bool(self._ema_cfg.get("enabled", False))
        self.notes = []
        self._log = log or (lambda tag, msg: None)
        self.val_loader = val_loader

        # dynamic 教师集合需要的信息: 当前 run 的 out_dir/前缀 + 加载工厂。
        self.out_dir = out_dir
        self.model_name = model_name
        self.mode = mode
        self.model_factory = model_factory
        self._hcfg = None
        self._src_dir = out_dir
        self._src_mode = mode
        self._dense = None
        self._dynamic_cache = {}
        self._acc_cache = {}       # ep -> val acc (ckpt 不可变, 可跨期复用)

        t = cfg["teacher"]
        # teacher.source 原先只声明、从不读取(389 份配置写了但全是 trajectory, 无后果)。
        # 2026-11-30 审计后接上: source=none 表示"不要教师", 与 hist/cf 的 enabled 无关。
        if str(t.get("source", "trajectory")) == "none":
            self.notes.append("teacher.source=none -> 不加载 T_hist / T_cf")
            self._log("DISTILL", self.notes[-1])
        else:
            self._build_hist(t["hist"], out_dir, model_name, mode, model_factory)
            self._build_cf(t["cf"], model)

    # ---------------- T_hist ----------------
    def _prep_teacher(self, m):
        """载入后按配置重估 BN 统计量, 否则准入判据看到的是被低估的精度。"""
        if not self._bn_recalib_on:
            return
        if self.bn_reset is None:
            self._log("DISTILL", "[BN] 教师 BN 重估未接上(bn_reset=None), "
                                  "快照精度可能被低估, 准入判据偏严")
            return
        try:
            n = self.bn_reset(m)
            self._log("DISTILL", f"[BN] 教师 ckpt 重估 BN {n} 个 batch")
        except Exception as e:
            self._log("DISTILL", f"[BN] 教师 BN 重估失败({type(e).__name__}: {e}), "
                                  f"用 ckpt 自带统计量")

    def _build_hist(self, hcfg, out_dir, model_name, mode, model_factory):
        if not hcfg["enabled"]:
            return
        # 教师来源目录: 默认取本次 run 的 out_dir。跨目录(把"压缩前的起点模型"
        # 当教师)时由配置指定, 前缀里的 mode 也要跟着变。
        src_dir = hcfg.get("source_dir") or out_dir
        src_mode = hcfg.get("source_mode") or mode
        self._hcfg = hcfg
        self._bn_recalib_on = bool(hcfg.get("bn_recalib", True))
        self._src_dir = src_dir
        self._src_mode = src_mode
        self._hist_dir = hcfg.get("hist_dir") or out_dir

        # dynamic 模式: dense(热身末) + nearest(上一 epoch) + random(历史窗口)。
        # 不是静态取 earliest/mid/end; 每期由 refresh(current_epoch) 重新装。
        if bool(hcfg.get("dynamic", False)):
            cands = discover_hist_candidates(src_dir, model_name, src_mode)
            if not cands:
                raise RuntimeError(
                    f"T_hist dynamic=true 但 {src_dir}/checkpoints 下没有 "
                    f"{model_name}_{src_mode}_ep*.pt; 无法建立 dense 教师。")
            dense_ep = int(hcfg.get("dense_epoch", 50))
            exact = [(ep, p) for ep, p in cands if ep == dense_ep]
            if exact:
                dense_pair = exact[0]
            else:
                le = [(ep, p) for ep, p in cands if ep <= dense_ep]
                dense_pair = le[-1] if le else cands[-1]
                self._log("DISTILL",
                          f"T_hist dynamic: 没有 ep{dense_ep} dense 快照, "
                          f"回退到 ep{dense_pair[0]}")
            try:
                dense = load_teacher(model_factory, dense_pair[1], self.device)
                self._prep_teacher(dense)
            except Exception as e:
                raise RuntimeError(
                    f"T_hist dynamic: dense ep{dense_pair[0]} 加载失败: {e}")
            self._dense = (dense_pair[0], dense)
            self.hist = [self._dense]
            self.notes.append(f"T_hist dynamic: dense=ep{dense_pair[0]}")
            self._log("DISTILL", self.notes[-1])
            return

        cands = discover_hist_candidates(src_dir, model_name, src_mode)
        if not cands:
            # 必须硬失败。没有教师时软标签/特征锚/ref 位会全部静默关闭, 训练照跑、
            # 日志一切正常, 等于三项机制里的两项没开 —— 这种"实验白跑"比报错贵得多。
            ckpt_dir = os.path.join(src_dir, "checkpoints")
            near = []
            if os.path.isdir(ckpt_dir):
                near = sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".pt"))[:8]
            elif os.path.isdir(src_dir):
                near = sorted(os.listdir(src_dir))[:8]
            raise RuntimeError(
                f"T_hist 无候选: 找不到 {ckpt_dir}/{model_name}_{src_mode}_ep*.pt。"
                f" 该目录现有: {near or '目录不存在或为空'}。"
                f" 检查 source_dir / source_mode(跨目录取教师时要写那边的 mode, "
                f"例如 baseline) 与 ckpt 前缀是否对得上。")
        k = max(1, int(hcfg["max_count"]))
        if len(cands) < k:
            self._log("DISTILL",
                      f"T_hist 候选只有 {len(cands)} 个, 少于 max_count={k}, "
                      f"按实际 {len(cands)} 个取")
        picked = self._select(cands, k, hcfg["require_warmup_mid"],
                              hcfg.get("coordinate", "compression"),
                              hcfg.get("pick", "earliest"))
        for ep, path in picked:
            try:
                m = load_teacher(model_factory, path, self.device)
                self._prep_teacher(m)
                self.hist.append((ep, m))
            except Exception as e:                      # 单个坏 ckpt 不该拖垮整次训练
                self._log("DISTILL", f"教师 ep{ep} 加载失败, 跳过: {e}")
        # 附加教师: 跨 run 直接指名 epoch, 用于多教师投票(需要覆盖不同压缩程度,
        # 单靠主源的 max_count 在短跑臂里凑不出第二个快照)。
        # 两种写法可并存, 依次追加:
        #   1) 标量: extra_source_dir + extra_source_mode + extra_source_epochs
        #   2) 多目录: extra_sources: [{dir, mode, epochs}, ...]
        # 常规用法仍是一个 output 内选(压缩中选, 主源)。多目录只在主源凑不出
        # 多个不同压缩程度的快照时用(warmup 只有终局 ckpt 就属于这种)。
        _xsrc = []
        xsd = hcfg.get("extra_source_dir")
        xeps = hcfg.get("extra_source_epochs") or []
        if xsd and xeps:
            _xsrc.append({"dir": xsd,
                          "mode": hcfg.get("extra_source_mode") or src_mode,
                          "epochs": list(xeps),
                          "tag": "extra_source_dir"})
        for _i, one in enumerate(hcfg.get("extra_sources") or []):
            if not isinstance(one, dict):
                self._log("DISTILL", f"extra_sources[{_i}] 不是 dict, 跳过")
                continue
            _d = one.get("dir")
            _e = one.get("epochs") or []
            if not _d or not _e:
                self._log("DISTILL",
                          f"extra_sources[{_i}] 缺 dir 或 epochs, 跳过")
                continue
            _xsrc.append({"dir": _d,
                          "mode": one.get("mode") or src_mode,
                          "epochs": list(_e),
                          "tag": f"extra_sources[{_i}]"})
        if _xsrc:
            seen = {e for e, _ in self.hist}
            for xs in _xsrc:
                xdir, xm = xs["dir"], xs["mode"]
                for xep in xs["epochs"]:
                    xep = int(xep)
                    if xep in seen:
                        self._log("DISTILL",
                                  f"附加教师 ep{xep} 与已载入教师重号, 跳过"
                                  f"({xdir}/{xs['tag']}); ep 号须全局唯一")
                        continue
                    p = os.path.join(xdir, "checkpoints",
                                     f"{model_name}_{xm}_ep{xep}.pt")
                    if not os.path.exists(p):
                        self._log("DISTILL",
                                  f"附加教师 ep{xep} 不存在: {p}")
                        continue
                    try:
                        m = load_teacher(model_factory, p, self.device)
                        self._prep_teacher(m)
                        self.hist.append((xep, m))
                        seen.add(xep)
                    except Exception as e:
                        self._log("DISTILL",
                                  f"附加教师 ep{xep} 加载失败({xdir}): {e}")

        if not self.hist:
            raise RuntimeError(
                f"T_hist 候选 {len(cands)} 个但全部加载失败(见上面的 [DISTILL] 失败原因), "
                "教师池为空会让软标签/特征锚/ref 位静默关闭。")
        if self.hist:
            delta = float(hcfg.get("admit_acc_delta", 0.0))
            # 准入判据: 教师精度不得低于学生太多。实测学生 ep15 val 49.57%,
            # 而 ep5/ep10 只有 43.74%/47.78% —— 两个"可靠教师"其实都比学生弱
            # 5.8/1.8 pt, 拿它们的软标签与特征锚去拽学生, 方向是错的。
            if delta > 0 and self.val_loader is None:
                self._log("DISTILL",
                          "教师准入判据未生效: val_loader=None(admit_acc_delta"
                          " 被静默跳过, 教师池不按精度筛选)")
            if self.val_loader is not None and delta > 0:
                s_acc = quick_acc(self.model, self.val_loader, self.device)
                scored = []
                for ep, m in self.hist:
                    t_acc = quick_acc(m, self.val_loader, self.device)
                    scored.append((ep, m, t_acc))
                    if t_acc is not None and t_acc >= s_acc - delta:
                        self._log("DISTILL",
                                  f"教师 ep{ep} 准入通过: acc {t_acc:.4f} "
                                  f"(学生 {s_acc:.4f}, 容差 {delta})")
                    else:
                        self._log("DISTILL",
                                  f"教师 ep{ep} 准入被拒: acc {t_acc:.4f} < "
                                  f"学生 {s_acc:.4f} - {delta}")
                kept = [(ep, m) for ep, m, t_acc in scored
                        if t_acc is not None and t_acc >= s_acc - delta]
                if not kept:
                    # 起点本身就高于全部历史快照时(学生即全程最强), 轨迹教师
                    # 天然全部'劣于学生'。空池不是错误, 但静默空跑会关掉软标签/
                    # 特征锚/ref 位, 所以保底留下精度最高的那一个当弱正则。
                    best = max((x for x in scored if x[2] is not None),
                               key=lambda x: x[2], default=None)
                    if best is None:
                        raise RuntimeError(
                            "T_hist 准入判据下教师池为空且精度评测失败")
                    kept = [(best[0], best[1])]
                    self._log("DISTILL",
                              f"[WARN] 全部教师弱于学生(学生 {s_acc:.4f}, 最强 "
                              f"ep{best[0]} {best[2]:.4f}): 保底保留该教师作弱正则")
                self.hist = kept
            eps = [e for e, _ in self.hist]
            if self.hist:
                self.notes.append(f"T_hist 就绪: {len(self.hist)} 个(ep={eps})")
                self._log("DISTILL", self.notes[-1])

    @staticmethod
    def _select(cands, k, require_mid, coordinate="compression", pick="earliest"):
        """选教师快照。E4 要比较三种坐标口径, 所以这里把"怎么排序"和"从哪起选"
        分开: coordinate 决定间距口径, pick 决定锚点是整条轨迹的哪一端。
        """
        if coordinate == "epoch_even" and k > 1:
            # 按 epoch 等距取点(含首尾): 与"压缩更少优先"的口径做对照
            n = len(cands)
            idxs = sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
            chosen = [cands[i] for i in idxs]
            if cands[-1] not in chosen:
                chosen.append(cands[-1])
            return chosen[:k]

        anchor = {"earliest": 0, "mid": len(cands) // 2,
                  "end": len(cands) - 1}.get(pick, 0)
        chosen = [cands[anchor]]
        if k >= 2 and require_mid and len(cands) > 1:
            mid = cands[len(cands) // 2]
            if mid[0] != chosen[0][0]:
                chosen.append(mid)
        # 补位方向必须跟锚点一致: pick="end" 时从尾部往外补。此前一直从 cands[0]
        # 起补, pick=end + max_count=3 会选出 [ep200, ep10, ep20](最强 + 两个最弱),
        # 正是"教师池看着是 3 个、实际两个是废物"这种静默退化的来源。
        order = list(reversed(cands)) if pick == "end" else cands
        for c in order:
            if len(chosen) >= k:
                break
            if c[0] not in [x[0] for x in chosen]:
                chosen.append(c)
        return chosen[:k]

    def _pool_acc(self, ep, path=None):
        """学生(ep=None) / 候选教师的 val acc。教师按 ep 缓存(ckpt 不可变),
        学生不缓存 —— 每期都在变, 缓存了会让阈值失真。
        admit_acc_batches: 只跑前 N 个 batch(2560 张, 约 0.4% 误差), 阈值是 2pt
        量级, 够用, 且把每期的评测成本压到 1s 以内。"""
        mb = int(self._hcfg.get("admit_acc_batches", 10) or 10)
        if ep is None:
            return quick_acc(self.model, self.val_loader, self.device, max_batches=mb)
        if ep in self._acc_cache:
            return self._acc_cache[ep]
        m = self._dynamic_cache.get(ep)
        if m is None:
            m = load_teacher(self.model_factory, path, self.device)
            self._dynamic_cache[ep] = m
        acc = quick_acc(m, self.val_loader, self.device, max_batches=mb)
        self._acc_cache[ep] = acc
        return acc

    def _dir_gate_scores(self, pairs, gate):
        """U2 方向门: 教师给的软标签方向是否与监督方向一致。

        对同一批样本算两条梯度(都对**学生**参数):
          g_ce = ∇ CE(student, y)          —— 监督方向
          g_kd = ∇ KL(softmax(T/τ) ‖ softmax(S/τ)) —— 教师想拽的方向
        取余弦。cos<τ 的教师等于"往正确方向的反面拉", 这样的教师不该进池
        (同"固定选教师"场景: force_epochs 里方向反的那个会被这条剔掉)。

        代价: 每个候选取 batches 个前向 + 2×batches 次常规反向, 每期一次。
        必须把 RNG 与 BN 状态原样还原, 否则这条门会变成"臂之间不唯一变量"
        (DataLoader 每次建迭代器都会从 CPU RNG 抽 base_seed, 实测能挪 0.26%)。
        """
        if self.val_loader is None or not pairs:
            return {}, "无 val_loader, 方向门跳过"
        tau = float(gate.get("tau", 0.0) or 0.0)
        nb = max(1, int(gate.get("batches", 2) or 2))
        temp = float(gate.get("temp", 4.0) or 4.0)
        # 一批样本, 所有候选共用(省 IO, 也保证候选之间可比)
        _cpu_rng = torch.get_rng_state()
        _cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        bn_state, was_training = [], self.model.training
        for m in self.model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                bn_state.append((m, m.running_mean.clone(), m.running_var.clone(),
                                 m.num_batches_tracked.clone(), m.training))
                m.eval()
        scores = {}
        try:
            it = iter(self.val_loader)
            xs, ys = [], []
            for _ in range(nb):
                try:
                    xb, yb = next(it)
                except StopIteration:
                    break
                xs.append(xb.to(self.device, non_blocking=True))
                ys.append(yb.to(self.device, non_blocking=True))
            params = [p for p in self.model.parameters() if p.requires_grad]
            for ep, teacher in pairs:
                cos_list = []
                try:
                    for X, y in zip(xs, ys):
                        s = self.model(X)
                        g_ce = torch.autograd.grad(
                            F.cross_entropy(s, y), params, retain_graph=True,
                            allow_unused=True)
                        with torch.no_grad():
                            t = teacher(X)
                        kd = F.kl_div(F.log_softmax(s / temp, dim=1),
                                      F.softmax(t / temp, dim=1),
                                      reduction="batchmean") * (temp ** 2)
                        g_kd = torch.autograd.grad(kd, params, retain_graph=False,
                                                   allow_unused=True)
                        a = torch.cat([g.reshape(-1) for g in g_ce if g is not None])
                        b = torch.cat([g.reshape(-1) for g in g_kd if g is not None])
                        n = float(a.norm() * b.norm())
                        if n > 1e-12:
                            cos_list.append(float(torch.dot(a, b) / n))
                        self.model.zero_grad(set_to_none=True)
                except Exception as e:                        # 单个候选算不出不该拖垮整次训练
                    self._log("DISTILL", f"方向门: ep{ep} 计算失败, 按弃权处理: {e}")
                    continue
                if cos_list:
                    scores[ep] = sum(cos_list) / len(cos_list)
        finally:
            torch.set_rng_state(_cpu_rng)
            if _cuda_rng is not None:
                torch.cuda.set_rng_state_all(_cuda_rng)
            for m, rm, rv, nb_t, tr in bn_state:
                m.running_mean.copy_(rm)
                m.running_var.copy_(rv)
                m.num_batches_tracked.copy_(nb_t)
                m.train(tr)
            self.model.train(was_training)
        kept = [ep for ep, _ in pairs if scores.get(ep, 1.0) >= tau]
        msg = (f"方向门(τ={tau}): " +
               ", ".join(f"ep{ep} cos={scores[ep]:.3f}" for ep in sorted(scores)) +
               (f" -> 剔除 ep{[ep for ep, _ in pairs if ep not in kept]}" if len(kept) < len(pairs) else " -> 全留"))
        return kept, msg

    def refresh(self, current_epoch):
        """dynamic 模式: 每期刷新 nearest / random, dense 保持不变。

        current_epoch 用 1-based 绝对 epoch(与 ckpt 文件名一致)。调用方在
        train_one_epoch 之前调用; 只扫描 <= current_epoch-1 的快照, 避免把
        还没训练完的当前权重当教师。
        """
        if self._dense is None or not bool((self._hcfg or {}).get("dynamic", False)):
            return
        if current_epoch is None or current_epoch <= 1:
            return
        scan_dir = getattr(self, "_hist_dir", None) or self.out_dir
        prefix_mode = None if scan_dir == self.out_dir else self._src_mode
        cands = discover_hist_candidates(
            scan_dir, self.model_name, self.mode, prefix_mode=prefix_mode,
            max_epoch=int(current_epoch) - 1)
        if not cands:
            return
        dense_ep = self._dense[0]
        dense_model = self._dense[1]

        near_window = max(1, int(self._hcfg.get("nearest_window", 3)))
        near_pool = [(ep, p) for ep, p in cands
                     if ep != dense_ep and ep >= int(current_epoch) - near_window]
        nearest = near_pool[-1] if near_pool else None

        # F7: EMA 教师顶替 nearest 位 —— 期内 390 step 的教师滞后由 step 级 EMA
        # 补上(nearest 是上一期的快照, 期内完全不动)。commit 时(每期开始)重置为学生。
        if self._ema_on:
            self._ensure_ema()
            self.reset_ema()

        random_window = max(1, int(self._hcfg.get("random_window", 20)))
        rand_pool = [(ep, p) for ep, p in cands
                     if ep != dense_ep and (nearest is None or ep != nearest[0])
                     and ep >= int(current_epoch) - random_window]

        # 随机教师从"通过精度阈值"的候选里抽, 而不是先抽再否决。
        # 依据: cosine 臂 ep60 里随机位抽到 ep56(val 0.7399), 靠 CKA 0.977 拿到
        # 43.6% 的权重, 而 admit_acc_delta 在 dynamic 路径上此前完全没生效
        # (refresh() 提前 return, 准入代码只挂在静态路径)。精度按 epoch 缓存
        # (ckpt 不可变), 每期最多只付若干个前向。
        if (bool(self._hcfg.get("admit_dynamic", False))
                and self.val_loader is not None and rand_pool):
            delta = float(self._hcfg.get("admit_acc_delta", 0.0))
            value = float(self._hcfg.get("admit_value", 0.0) or 0.0)
            if delta > 0 or value > 0:
                # 准入评测会建 DataLoader 迭代器, 而每个 iterator 都会从主进程
                # CPU RNG 抽 base_seed —— 不隔离的话 MGD 的 torch.rand_like(mask)
                # 流会整体移位, 臂就不再是"唯一变量"(实测同教师集下 ep3 val 已差 0.26%)。
                _cpu_rng = torch.get_rng_state()
                _cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                try:
                    s_acc = self._pool_acc(None)
                    accs = [(ep, p, self._pool_acc(ep, path=p)) for ep, p in rand_pool]
                finally:
                    torch.set_rng_state(_cpu_rng)
                    if _cuda_rng is not None:
                        torch.cuda.set_rng_state_all(_cuda_rng)

                if value > 1:
                    # 个数模式: 不设精度门槛, 直接取精度最高的前 int(v) 个
                    n_keep = min(int(value), len(accs))
                    ranked = sorted(accs, key=lambda t: -t[2])[:n_keep]
                    eligible = [(ep, p) for ep, p, _ in ranked]
                    rule = f"取精度最高前 {n_keep} 个"
                elif value > 0:
                    thr = value * s_acc
                    eligible = [(ep, p) for ep, p, a in accs if a >= thr]
                    rule = f"教师 >= {value:.3f}*学生({s_acc:.4f}) = {thr:.4f}"
                else:
                    eligible = [(ep, p) for ep, p, a in accs if a >= s_acc - delta]
                    rule = f"学生 {s_acc:.4f} - {delta:.3f}"

                rejected = [e for e, _ in rand_pool if e not in {x for x, _ in eligible}]
                if rejected or value > 0:
                    self._log("DISTILL",
                              f"随机教师准入: {rule} -> 候选 {len(rand_pool)} "
                              f"剔 {rejected}, 余 {[(e, round(a, 4)) for e, _, a in accs if e in {x for x, _ in eligible}]}")
                rand_pool = eligible
        # U2 方向门: 精度合格的候选里, 还有"梯度方向与监督方向相反"的 ——
        # 精度只说明它自己强, 不说明它拽学生拽得对。cos<tau 的直接不进抽签池。
        _gate = self._hcfg.get("dir_gate") or {}
        if bool(_gate.get("enabled", False)) and rand_pool:
            _pairs, _dir_cache = [], {}
            for ep, path in rand_pool:
                m = self._dynamic_cache.get(ep)
                if m is None:
                    try:
                        m = load_teacher(self.model_factory, path, self.device)
                        _dir_cache[ep] = m
                    except Exception as e:
                        self._log("DISTILL", f"方向门: 教师 ep{ep} 加载失败, 跳过该候选: {e}")
                        continue
                _pairs.append((ep, m))
            _kept, _msg = self._dir_gate_scores(_pairs, _gate)
            self._log("DISTILL", f"随机教师{_msg}")
            if _kept:
                rand_pool = [t for t in rand_pool if t[0] in set(_kept)]
            self._dynamic_cache.update(_dir_cache)
        random_pair = None
        if rand_pool:
            seed = int(self._hcfg.get("random_seed", 1)) + int(current_epoch)
            random_pair = random.Random(seed).choice(rand_pool)

        def _get(pair):
            if pair is None:
                return None
            ep, path = pair
            cached = self._dynamic_cache.get(ep)
            if cached is not None:
                return (ep, cached)
            try:
                m = load_teacher(self.model_factory, path, self.device)
            except Exception as e:
                self._log("DISTILL", f"dynamic 教师 ep{ep} 加载失败, 跳过: {e}")
                return None
            self._dynamic_cache[ep] = m
            return (ep, m)

        # force_epochs: 把教师集从"抽签"里摘出来(单变量判据用)
        force = [int(e) for e in (self._hcfg.get("force_epochs") or [])]
        if force:
            by_ep = {e: p for e, p in cands}
            kept = [self._dense]
            for e in force:
                p = by_ep.get(e)
                if p is None:
                    self._log("DISTILL", f"force_epochs: ep{e} 不在扫描目录, 跳过")
                    continue
                pair = _get((e, p))
                if pair is not None and pair[0] not in [x for x, _ in kept]:
                    kept.append(pair)
            # U2 方向门也管"固定选的教师": 钉死的快照若方向反了, 同样是拖后腿。
            # dense 位(dense 是热身末的强教师, 作参照留着)不参与剔除。
            if bool((self._hcfg.get("dir_gate") or {}).get("enabled", False)) and len(kept) > 1:
                _kept_eps, _msg = self._dir_gate_scores(kept[1:], self._hcfg["dir_gate"])
                self._log("DISTILL", f"固定教师{_msg}")
                kept = [kept[0]] + [pr for pr in kept[1:] if pr[0] in set(_kept_eps)]
            self.hist = kept[:int(self._hcfg.get("max_count", 3))]
            keep_eps = {e for e, _ in self.hist}
            self._dynamic_cache = {e: m for e, m in self._dynamic_cache.items()
                                   if e in keep_eps}
            self.notes = [f"T_hist forced: ep={[e for e, _ in self.hist]}"
                          + f" (dir={scan_dir})"]
            self._log("DISTILL", self.notes[-1])
            return

        if self._ema_on and nearest is not None:
            # 沿用 nearest 的 epoch 标签(CKA 键 / teacher_type 判据都按它走), 权重换成 EMA
            near_pair = (nearest[0], self.ema)
        else:
            near_pair = _get(nearest)
        rand_pair = _get(random_pair)
        kept = [self._dense]
        for pair in (near_pair, rand_pair):
            if pair is not None and pair[0] not in [e for e, _ in kept]:
                kept.append(pair)

        self.hist = kept
        # 只保留当前三个; 其余缓存释放, 避免显存随 epoch 增长。
        keep_eps = {e for e, _ in kept}
        self._dynamic_cache = {e: m for e, m in self._dynamic_cache.items()
                               if e in keep_eps}
        eps = [e for e, _ in kept]
        self.notes = [f"T_hist dynamic: dir={getattr(self, '_hist_dir', '')} ep={eps}"
                      + (" [nearest=EMA]" if self._ema_on else "")]
        self._log("DISTILL", self.notes[-1])

    # ---------------- F7: step 级 EMA 教师 ----------------
    def _ensure_ema(self):
        if self.ema is not None:
            return
        self.ema = copy.deepcopy(self.model)
        self.ema.requires_grad_(False)
        self.ema.eval()

    def reset_ema(self):
        """commit 时把 EMA 拉回当前学生: 跨期不继承旧漂移, 只补期内滞后。"""
        if not self._ema_on or self.ema is None:
            return
        with torch.no_grad():
            for pe, ps in zip(self.ema.parameters(), self.model.parameters()):
                pe.copy_(ps.detach())
            for be, bs in zip(self.ema.buffers(), self.model.buffers()):
                be.copy_(bs.detach())

    def step_ema(self, step):
        """每 every_steps 步更新一次: θ_ema = decay*θ_ema + (1-decay)*θ。"""
        if not self._ema_on or self.ema is None:
            return
        every = max(1, int(self._ema_cfg.get("every_steps", 10)))
        if step % every != 0:
            return
        d = float(self._ema_cfg.get("decay", 0.99))
        with torch.no_grad():
            for pe, ps in zip(self.ema.parameters(), self.model.parameters()):
                pe.mul_(d).add_(ps.detach(), alpha=1.0 - d)
            # BN 统计量直接跟(EMA 一份 BN running stats 没意义, 会让教师和学生的
            # 归一化口径错开, 特征距离失真)
            for be, bs in zip(self.ema.buffers(), self.model.buffers()):
                be.copy_(bs.detach())

    # ---------------- T_cf ----------------
    def _build_cf(self, ccfg, model):
        """S1 影子副本: 结构、剪枝掩码、量化参数全都照抄当前模型。"""
        if not ccfg["enabled"]:
            return
        self.cf = copy.deepcopy(model)
        self.cf.requires_grad_(False)
        self.cf.eval()
        if ccfg["implement"] != "shadow":
            self.notes.append(f"teacher.cf.implement={ccfg['implement']} 尚未实现, "
                              "本次按 shadow 处理")
            self._log("DISTILL", self.notes[-1])

    # ---------------- 查询 ----------------
    def all_hist(self, max_t=None):
        """教师池里按 hist 顺序(压缩最少在前)取前 max_t 个, 供多教师投票用。"""
        if max_t is None or int(max_t) <= 0:
            return list(self.hist)
        return list(self.hist)[:int(max_t)]

    @property
    def has_hist(self):
        return len(self.hist) > 0

    @property
    def has_cf(self):
        return self.cf is not None

    def primary_hist(self):
        """软标签/特征锚用第一个(最早 = 压缩最少 = 最可靠)。"""
        return self.hist[0][1] if self.hist else None

    def describe(self):
        return " ".join(self.notes) if self.notes else "教师池为空"
