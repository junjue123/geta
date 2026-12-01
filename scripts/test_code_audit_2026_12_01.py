"""2026-12-01 代码审核回归测试；仅 CPU 最小输入，不启动训练。"""

import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from only_train_once.distillation import config as DC
from only_train_once.distillation.decision_terms import PGDecisionTerm
from only_train_once.distillation.runtime import DistillRuntime
from only_train_once.distillation.terms import QuantGridTerm
from only_train_once.optimizer.geta import RCAJSBudgetPolicy, RCAJSController
from train import build_model


def test_degenerate_fixed_ref_normalization():
    """全错退化组在 fixed/hybrid + normalize_std 下不得被放大百万倍。"""
    class ZeroModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3 * 4 * 4, 10)

        def forward(self, x):
            return self.fc(x.flatten(1)) * 0.0

    for mode in ("fixed_ref", "hybrid_ref"):
        model = ZeroModel()
        cfg = {"decision": {
            "group_size": 2, "augment_modes": ["identity", "flip"],
            "severity": "light", "view_bn": "eval", "dec_lambda": 1.0,
            "reward": {"correctness": True, "correctness_mode": "binary",
                       "margin_temp": 1.0, "teacher_agreement": 0.0,
                       "clean_consistency": 0.0, "teacher_kl": 0.0, "kl_temp": 2.0},
            "advantage": {"mode": mode, "normalize_std": True},
            "ref_kl": {"enabled": False, "beta": 0.0},
        }}
        rt = SimpleNamespace(
            model=model, cfg=cfg, step=0,
            pool=SimpleNamespace(has_hist=False), _warn_once=lambda *args: None,
            _adv_neg_streak=0, log=lambda *args: None, ref_on=False,
            _ref_mode="legacy", _sparsity=None, _gate_scale=lambda: 1.0)
        x = torch.randn(2, 3, 4, 4)
        dec, stats = PGDecisionTerm().compute(
            rt, x, torch.ones(2, dtype=torch.long), model(x).detach())
        assert torch.isfinite(dec), (mode, dec)
        assert stats["r_std"] == 0.0, (mode, stats)
        assert abs(float(dec)) < 10.0, (mode, dec, stats)
        dec.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None)
    print("[PASS] fixed_ref/hybrid_ref 退化组归一化有界")


def test_quant_bits_guard():
    """1-bit 非法输入必须显式报错，8-bit 正常反传。"""
    raw = {"weight": {"enabled": True, "mode": "quant", "quant_bits": 1}}
    try:
        DC.resolve(raw)
    except DC.DistillConfigError:
        pass
    else:
        raise AssertionError("配置层未拒绝 quant_bits=1")

    p = torch.nn.Parameter(torch.tensor([0.1, 0.2]))
    rt = SimpleNamespace(_pairs=[(p, p.detach().clone())])
    term = QuantGridTerm()
    try:
        term.penalty(rt, {"quant_bits": 1, "quant_beta": 0.05, "quant_delta": 0.0})
    except ValueError:
        pass
    else:
        raise AssertionError("QuantGridTerm 未拒绝 quant_bits=1")

    penalty, _ = term.penalty(
        rt, {"quant_bits": 8, "quant_beta": 0.05, "quant_delta": 0.0})
    assert torch.isfinite(penalty)
    penalty.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    print("[PASS] quant_bits 非法输入显式失败，8-bit 反传正常")


def _feature_runtime(model, out_dir, extra):
    raw = {
        "enabled": True,
        "teacher": {"hist": {"enabled": True, "max_count": 1}},
        "feature": dict(
            {"enabled": True, "mode": "chan_kl", "taps": ["layer2"]}, **extra),
    }
    cfg = DC.resolve(raw)
    return DistillRuntime(
        cfg, model, torch.nn.CrossEntropyLoss(), torch.device("cpu"), str(out_dir),
        "resnet20", "daco",
        lambda: build_model("resnet20", torch.device("cpu"))[0])


def test_chan_kl_public_controls():
    """chan_kl 的 target_ratio 和中间 schedule 必须真正改变 loss。"""
    torch.manual_seed(7)
    model, _ = build_model("resnet20", torch.device("cpu"))
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        (out_dir / "checkpoints").mkdir()
        torch.save(model.state_dict(),
                   out_dir / "checkpoints" / "resnet20_daco_ep3.pt")
        with torch.no_grad():
            for p in model.parameters():
                if p.dim() >= 2:
                    p.add_(0.01 * torch.randn_like(p))
        x = torch.randn(2, 3, 32, 32)
        base = _feature_runtime(model, out_dir, {})
        target = _feature_runtime(model, out_dir, {"target_ratio": 0.05})
        sched = _feature_runtime(model, out_dir, {
            "schedule": {"enabled": True, "mode": "decay",
                         "start_sparsity": 0.0, "end_sparsity": 1.0}})
        sched._sparsity = 0.5
        lb, sb = base._feature_loss(x, ce_ref=2.0)
        lt, st = target._feature_loss(x, ce_ref=2.0)
        ls, ss = sched._feature_loss(x, ce_ref=2.0)
        assert float(lb) != 0.0
        assert math.isclose(float(lt), 0.1, rel_tol=1e-5, abs_tol=1e-5), (lt, st)
        assert math.isclose(st["feat_ratio"], 0.05, rel_tol=1e-5, abs_tol=1e-5), st
        torch.testing.assert_close(ls, lb * 0.5)
        assert ss["feat_schedule"] == 0.5 and sb["feat_schedule"] == 1.0
    print("[PASS] chan_kl target_ratio/schedule 生效")


def test_rcajs_fractional_target():
    """6 组、25% 目标统一为剪 2 组；剪 1 组时不得提前停止。"""
    ctl = RCAJSController(total_groups=6, target_sparsity=0.25, device="cpu")
    assert ctl.target_num_groups == 4
    assert not ctl.step(num_pruned_groups=1)["early_stop"]
    assert ctl.step(num_pruned_groups=2)["early_stop"]

    ctl = RCAJSController(total_groups=6, target_sparsity=0.25, device="cpu")
    opt = SimpleNamespace(
        rcajs=ctl, total_num_groups=6, curr_pruning_period=1, pruning_periods=2)
    policy = RCAJSBudgetPolicy(opt)
    k, state = policy.step(torch.randn(6), pruned_count=1)
    assert k == 1 and not state["early_stop"], (k, state)
    print("[PASS] RCAJS 分数目标、预算上限和早停口径一致")


def main():
    test_degenerate_fixed_ref_normalization()
    test_quant_bits_guard()
    test_chan_kl_public_controls()
    test_rcajs_fractional_target()
    print("全部代码审核回归测试通过")


if __name__ == "__main__":
    main()
