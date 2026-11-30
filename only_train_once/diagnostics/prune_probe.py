"""剪枝诊断探针: 逐 epoch 记录中间输出、权重、量化权重、BN 统计的变化。

目的不是加训练目标, 而是在 F5 这类"剪枝过程中特征蒸馏"的实验里回答:
  1. 中间层输出是在哪个 spars/bit 台阶上突变的?
  2. 权重本身变化有多大? latent weight 和 quantized weight 哪个先跳?
  3. BN running stats 是否和输出突变同步?

只读, 不参与反传; 失败时只打日志, 不中断训练。
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


class PruneProbe:
    def __init__(self, cfg, device, out_dir, log=None):
        self.cfg = cfg or {}
        self.device = device
        self.path = os.path.join(out_dir, "prune_probe.jsonl")
        self.log = log or (lambda tag, msg: None)
        self.every = max(1, int(self.cfg.get("every_epochs", 1)))
        self.batches = max(1, int(self.cfg.get("batches", 1)))
        self.layers = list(self.cfg.get("layers", ["layer1", "layer2", "layer3"]))
        self.eps = 1e-8
        self._step = 0
        self._probe_x = None
        self._prev = None

    # ---- 固定探针输入: 用验证集前 N 个 batch, 不随机 ----
    def _get_probe_x(self, loader):
        if self._probe_x is not None:
            return self._probe_x
        xs = []
        for i, batch in enumerate(loader):
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            xs.append(x.to(self.device))
            if i + 1 >= self.batches:
                break
        if not xs:
            return None
        self._probe_x = torch.cat(xs, dim=0)
        return self._probe_x

    # ---- 中间层输出 ----
    def _forward_features(self, model, x):
        store = {}
        handles = []

        def _mk(name):
            def _hook(_m, _inp, out):
                if isinstance(out, (tuple, list)):
                    out = out[0]
                if torch.is_tensor(out):
                    store[name] = out.detach().float().cpu().clone()
            return _hook

        for name in self.layers:
            mod = getattr(model, name, None)
            if mod is None:
                continue
            handles.append(mod.register_forward_hook(_mk(name)))
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                model(x)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)
        return store

    @staticmethod
    def _attn_map(f):
        # [B,C,H,W] -> 每样本归一化的空间 attention
        a = f.abs().pow(2).sum(dim=1, keepdim=True)
        a = a / (a.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)
        return a

    def _feature_stats(self, cur, prev):
        stats = {}
        for name, f in cur.items():
            s = {
                "shape": list(f.shape),
                "mean": _as_float(f.mean()),
                "std": _as_float(f.std(unbiased=False)),
                "abs_mean": _as_float(f.abs().mean()),
            }
            if prev is not None and name in prev and tuple(prev[name].shape) == tuple(f.shape):
                p = prev[name]
                s["rel_l2"] = _as_float(torch.norm(f - p) / (torch.norm(p) + self.eps))
                s["cos"] = _as_float(F.cosine_similarity(
                    f.flatten(1), p.flatten(1), dim=1, eps=self.eps).mean())
                a, pa = self._attn_map(f), self._attn_map(p)
                s["attn_rel_l2"] = _as_float(torch.norm(a - pa) / (torch.norm(pa) + self.eps))
            elif prev is not None and name in prev:
                s["shape_changed"] = True
            stats[name] = s
        return stats

    # ---- latent weights ----
    def _snap_weights(self, model):
        out = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                out[name] = p.detach().float().cpu().clone()
        return out

    @staticmethod
    def _group_name(name):
        return name.split(".")[0] if "." in name else name

    def _weight_stats(self, cur, prev):
        groups = {}
        all_rels = []
        for name, w in cur.items():
            if prev is None or name not in prev:
                continue
            p = prev[name]
            if tuple(p.shape) != tuple(w.shape):
                continue
            rel = _as_float(torch.norm(w - p) / (torch.norm(p) + self.eps))
            if rel is None:
                continue
            groups.setdefault(self._group_name(name), []).append(rel)
            all_rels.append(rel)
        out = {g: {"mean_rel": sum(v) / len(v), "max_rel": max(v), "n": len(v)}
               for g, v in groups.items()}
        if all_rels:
            out["_all"] = {"mean_rel": sum(all_rels) / len(all_rels),
                           "max_rel": max(all_rels), "n": len(all_rels)}
        return out

    # ---- quantized weights ----
    def _snap_quant_weights(self, model):
        out = {}
        with torch.no_grad():
            for name, m in model.named_modules():
                if not hasattr(m, "quantize_weight") or not hasattr(m, "weight"):
                    continue
                w = getattr(m, "weight", None)
                if not torch.is_tensor(w):
                    continue
                try:
                    out[name] = m.quantize_weight(w).detach().float().cpu().clone()
                except Exception:
                    continue
        return out

    def _quant_stats(self, cur, prev):
        out = {}
        rels = []
        changed = []
        for name, w in cur.items():
            if prev is None or name not in prev:
                continue
            p = prev[name]
            if tuple(p.shape) != tuple(w.shape):
                continue
            rels.append(_as_float(torch.norm(w - p) / (torch.norm(p) + self.eps)))
            changed.append(_as_float((w != p).float().mean()))
        rels = [x for x in rels if x is not None]
        changed = [x for x in changed if x is not None]
        if rels:
            out["mean_rel"] = sum(rels) / len(rels)
            out["max_rel"] = max(rels)
            out["n"] = len(rels)
        if changed:
            out["mean_changed_frac"] = sum(changed) / len(changed)
            out["max_changed_frac"] = max(changed)
        return out

    # ---- BN running stats ----
    def _snap_bn(self, model):
        out = {}
        for name, m in model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if getattr(m, "running_mean", None) is None:
                    continue
                out[name] = (
                    m.running_mean.detach().float().cpu().clone(),
                    m.running_var.detach().float().cpu().clone(),
                )
        return out

    def _bn_stats(self, cur, prev):
        out = {}
        mean_rels, var_rels = [], []
        for name, (mean, var) in cur.items():
            if prev is None or name not in prev:
                continue
            pm, pv = prev[name]
            mean_rels.append(_as_float(torch.norm(mean - pm) / (torch.norm(pm) + self.eps)))
            var_rels.append(_as_float(torch.norm(var - pv) / (torch.norm(pv) + self.eps)))
        mean_rels = [x for x in mean_rels if x is not None]
        var_rels = [x for x in var_rels if x is not None]
        if mean_rels:
            out["mean_rel"] = sum(mean_rels) / len(mean_rels)
            out["max_rel"] = max(mean_rels)
        if var_rels:
            out["var_mean_rel"] = sum(var_rels) / len(var_rels)
            out["var_max_rel"] = max(var_rels)
        return out

    def run(self, model, loader, metrics, ep, phase, lr):
        self._step += 1
        if (self._step - 1) % self.every != 0:
            return None
        # [RNG 隔离] 首次 _get_probe_x 会 iter(loader) 一次; 每次建迭代器都要从主进程
        # 全局 RNG 取一次 _base_seed(与 num_workers 无关), 会让"开探针"与"关探针"两臂
        # 的增强随机流错位一位。探针声明只读, 这里保存/复原 RNG, 保证训练轨迹逐位不变。
        _rng_cpu = torch.get_rng_state()
        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            x = self._get_probe_x(loader)
            if x is None:
                return None

            feats = self._forward_features(model, x)
            weights = self._snap_weights(model)
            qweights = self._snap_quant_weights(model)
            bns = self._snap_bn(model)

            prev = self._prev or {}
            spars = _as_float(metrics.get("group_sparsity"))
            prev_spars = prev.get("spars")
            rec = {
                "ep": int(ep),
                "phase": str(phase),
                "lr": _as_float(lr),
                "spars": spars,
                "prev_spars": prev_spars,
                "spars_delta": (_as_float(spars - prev_spars)
                                if spars is not None and prev_spars is not None else None),
                "prune_ratio": _as_float(metrics.get("prune_ratio")),
                "avg_weight_bit": _as_float(metrics.get("avg_wb")),
                "overall_compress": _as_float(metrics.get("overall_compress")),
                "feat": self._feature_stats(feats, prev.get("feat")),
                "weight": self._weight_stats(weights, prev.get("weight")),
                "quant_weight": self._quant_stats(qweights, prev.get("quant_weight")),
                "bn": self._bn_stats(bns, prev.get("bn")),
            }
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as e:
                self.log("DIAG", f"probe 写入失败: {e}")

            # 控制台只打一行, 重点看 feat rel / quant weight rel / BN
            parts = []
            for name in self.layers:
                s = rec["feat"].get(name, {})
                if "rel_l2" in s:
                    parts.append(f"{name}:rel={s['rel_l2']:.3f},cos={s['cos']:.3f}")
                elif s.get("shape_changed"):
                    parts.append(f"{name}:shape_changed")
            w = rec["weight"].get("_all", {})
            q = rec["quant_weight"]
            bn = rec["bn"]
            msg = (f"ep{ep} {phase} spars={spars if spars is not None else 'NA'}"
                   f"(d={rec['spars_delta'] if rec['spars_delta'] is not None else 'NA'}) "
                   f"bit={rec['avg_weight_bit'] if rec['avg_weight_bit'] is not None else 'NA'} "
                   f"| " + " ".join(parts) +
                   f" | w_rel={w.get('mean_rel', float('nan')):.3f}"
                   f"(max={w.get('max_rel', float('nan')):.3f})"
                   f" q_rel={q.get('mean_rel', float('nan')):.3f}"
                   f" q_chg={q.get('mean_changed_frac', float('nan')):.3f}"
                   f" | bn_rel={bn.get('mean_rel', float('nan')):.3f}"
                   f" bn_var={bn.get('var_mean_rel', float('nan')):.3f}")
            self.log("DIAG", msg)

            self._prev = {
                "spars": spars,
                "feat": feats,
                "weight": weights,
                "quant_weight": qweights,
                "bn": bns,
            }
            return rec
        finally:
            torch.set_rng_state(_rng_cpu)
            if _rng_cuda is not None:
                torch.cuda.set_rng_state_all(_rng_cuda)
