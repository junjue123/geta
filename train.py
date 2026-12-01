#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
通用训练入口 (joint pruning + quantization)
===========================================
一个入口, 差异全部由 YAML 决定 —— 换配置不改代码:

    python train.py configs/compare_resnet20.yaml

YAML 覆盖的内容:
  · 训练调度: epochs / warmup_epochs / lr / lr_eta_min_ratio / variant / seed
  · 数据: data_dir / batch_size / num_workers
  · 剪枝: prune_shape(cosine|linear) / prune_floor / prune_budget(fixed|rcajs)
  · 压缩超参: target_group_sparsity / bit 上下界 / phi_b / phi_a / kappa / W /
              beta_p / DGD 噪声
  · 模式: modes=baseline,daco (同一进程内串行跑, 共享数据与调度)
  · baseline 关断项: baseline_override 块 (纯 GETA: 无 RCAJS/MCSS/DGD)
  · 日志: logging.level / logging.file

优先级: 命令行 > YAML > 脚本内置默认值。
每次运行会落盘两份可回溯记录:
  {out}/run_config.yaml   本次最终生效的全部配置快照(含 argv / PAPER_DEFAULTS)
  {out}/train.log         统一格式日志 "[时间][TAG] 内容"

每 epoch 记录: loss / acc / sparsity / w_bit / a_bit / CR_bops / lr / 耗时,
并提取 10 类特征原型 (num_epochs, 10, 64) 供 t-SNE 轨迹图使用。

用法:
  python train.py configs/compare_resnet20.yaml                      # 正式跑
  python train.py configs/compare_resnet20.yaml --quick-test         # 临时覆盖
  python train.py configs/compare_resnet20.yaml --modes daco         # 只跑一侧
  python train.py configs/compare_resnet20.yaml --log-level debug    # 看 MCSS 明细
"""

import os
import io
import re
import difflib
import sys
import csv
import json
import time
import random
import argparse
import math
import logging
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# 框架根目录: 必须在 import only_train_once 之前确定
# 用 --root 可以把同一份实验代码指向另一个框架副本(例如微软原版 origin/main),
# 保证"我们 vs 原版"的对比在数据/调度/指标上完全一致, 只有框架实现不同。
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--root", default=None)
_known, _ = _pre.parse_known_args()
FRAMEWORK_ROOT = os.path.abspath(_known.root or _SCRIPT_DIR)


def _find_config_path(argv):
    """从命令行里找 YAML 配置路径。

    不能用 argparse 的位置参数来捕获配置文件: parse_known_args 不认识
    --warmup-epochs 之类的选项，会把紧跟其后的数值（例如 15）当成位置参数
    config，直接报 "配置文件不存在: 15"。这里改为显式扫描 argv：
      1) --config xxx.yaml
      2) 任意以 .yaml/.yml 结尾且不以 - 开头的参数（兼容 `script.py cfg.yaml`）
    """
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return argv[i + 1]
    for a in argv:
        if not a.startswith("-") and a.lower().endswith((".yaml", ".yml")):
            return a
    return None


_CONFIG_PATH = _find_config_path(sys.argv[1:])

sys.path.insert(0, FRAMEWORK_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from only_train_once import OTO
from only_train_once.quantization.quant_model import model_to_quantize_model
from only_train_once.quantization.quant_layers import QuantizationMode


def _resolve_data_dir(p):
    """数据目录始终相对本仓库解析, 不受 --root 切换框架影响"""
    return p if os.path.isabs(p) else os.path.join(_SCRIPT_DIR, p)


# ===========================================================================
# 统一日志: 终端 + {out}/train.log 双写, 每行固定格式 "[时间][TAG] 内容"
# TAG 约定: SYS/CONFIG/DATA/SCHED/PHI/BIT/EPOCH/RESUME/CKPT/PROTO/WARN/DONE
# ===========================================================================
_LOG_FH = None
_LOG_PATH = None
_PENDING = []   # 日志文件尚未打开时先缓存, 开档后按序补打

# 日志开关: 这些 tag 走 _log() 直写(不经过 logging), SwitchFilter 正则管不到,
# 所以在入队前按 tag 短路。默认档位见 only_train_once/utils/log_switches.py。
_LOG_TAG_SWITCH = {
    "PHI": "phi", "BIT": "bit", "PRUNE": "prune", "BN": "bn",
    "DISTILL": "distill", "DACF": "dacf", "GRAD": "grad",
}
_LOG_SW_ON = None   # 惰性绑定 log_switches.on, 未初始化时不过滤
_GN_ACC = []        # 每期 grad_norm 抽样(审计 2.4b): 见 train_one_epoch 末尾摘要


def open_log(path):
    global _LOG_FH, _LOG_PATH
    if _LOG_FH is not None:
        return
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    _LOG_FH = open(path, "a", encoding="utf-8")
    _LOG_PATH = path
    _log("SYS", f"日志文件 -> {os.path.abspath(path)}")


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def _sw_debug():
    """distill 日志开关是否被显式提到 debug(强制输出逐步体检)。异常时按 True 处理。"""
    try:
        from only_train_once.utils.log_switches import on as _on
        return bool(_on("distill", "debug"))
    except Exception:
        return True


def _log(tag, msg):
    global _LOG_SW_ON
    if _LOG_SW_ON is None:
        try:
            from only_train_once.utils.log_switches import on as _sw_on
            _LOG_SW_ON = _sw_on
        except Exception:
            _LOG_SW_ON = False
    if _LOG_SW_ON:
        _sw = _LOG_TAG_SWITCH.get(tag)
        if _sw is not None and not _LOG_SW_ON(_sw):
            return
    if _LOG_FH is None:
        _PENDING.append((tag, msg))
        return
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}][{tag:<6}] {msg}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def flush_pending():
    for tag, msg in _PENDING:
        _log(tag, msg)
    _PENDING.clear()


def _git_state():
    """当前 commit 与是否有未提交改动; 拿不到就返回 None, 不因为 git 缺失拖垮训练。"""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    try:
        out["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=here,
            stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=here,
            stderr=subprocess.DEVNULL).decode().strip()
        out["dirty"] = bool(dirty)
        if dirty:
            out["dirty_files"] = [ln[3:] for ln in dirty.splitlines()[:8]]
    except Exception:
        return None
    return out


def dump_run_config(args, path):
    """把本次运行的全部配置落一份 yaml, 保证任何一次实验都能回溯。"""
    try:
        import yaml
        payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "argv": sys.argv,
            "config_file": getattr(args, "config", None),
            "framework_root": FRAMEWORK_ROOT,
            "args": {k: v for k, v in sorted(vars(args).items())},
            "paper_defaults": dict(sorted(PAPER_DEFAULTS.items())),
            "baseline_override": dict(sorted(BASELINE_OVERRIDE.items())),
            "distill": DISTILL_CFG,     # 第3章蒸馏开关组的最终生效值(None=未启用)
            "git": _git_state(),        # 代码版本: 事后对不上 commit 的实验等于没有记录
        }
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
        _log("CONFIG", f"本次运行配置 -> {os.path.abspath(path)}")
    except Exception as e:  # noqa: BLE001
        _log("WARN", f"配置落盘失败: {e}")


# ===========================================================================
# 论文超参 (DACO.tex L385-387)
# ===========================================================================
PAPER_DEFAULTS = dict(
    target_group_sparsity=0.5,
    bit_reduction=1,
    min_bit_wt=4,      # b_ε = 4
    max_bit_wt=16,
    min_bit_act=2,
    max_bit_act=16,
    # 位宽上限下降方式: "step" 每期无条件降(原行为) / "auto" 只有 phi_b 越阈才降
    bit_schedule="step",
    # 每层(参数组)独立位宽上限: off 时行为不变; per_layer 时各自上限 + 掉得多就收紧
    bit_cap_mode="off",
    bit_cap_default=None,
    bit_cap_map=None,
    bit_cap_map_act=None,
    bit_cap_drop_threshold=2.0,
    bit_cap_step=1,
    bit_cap_floor=2,
    bit_cap_slow_layers=None,
    bit_cap_slow_interval=4,
    bit_cap_floor_map=None,
    bit_cap_pin=True,
    qm_refit="off",
    # 固定权重位宽: 非 None 时覆盖 min/max_bit_wt 并关闭 bit_reduction,
    # 让量化只学 scale/zero-point, 不再发生 16->14->12... 的自动降档。
    fixed_bit_wt=None,
    phi_b_threshold=0.9,
    phi_a_threshold=0.9,   # 激活位宽渐进收缩阈值 (与 phi_b 独立)
    kappa=0.5,
    W=5,
    beta_p=1.0,
    diffusion_noise_init=1e-4,
    diffusion_noise_ratio=0.5,
    # 重要性分数归一化口径: "global"(原版, 全模型单次 Frobenius) / "layer"(每层各自归一)
    score_norm="global",
    # 位宽降档限速: cap=单期 max_bit_wt 最大降幅(整数 bit, None=不限制), interval=两次降档最少间隔期数
    bit_drop_cap=None,
    bit_drop_interval=1,
    # 位宽逐步逼近: 每个投影期每层位宽最多下降这么多 bit(可小数), None=关闭(原行为)
    bit_anneal_step=None,
    # 量化参数边界守卫 (2026-11-25): q_m 是"量程", t 是幂指数, 二者原先无边界,
    # GD 可以把量程推到 0/负值 -> 饱和判据恒真、整层塌成常数 (实测 layer2.2.conv2).
    # none=原行为 | positive=q_m>=0 且 t 限幅 | scale=再贴 ratio*max|w| 下界
    qm_guard="positive",
    qm_scale_ratio=0.5,
    # 激活量程占 absmax 的比例 (2026-11-29): 4bit 下 absmax 被长尾撑大,
    # 实测 per-layer MSE 最优 ≈0.41*absmax; 权重仍按 per-channel absmax 不裁。
    # 1.0 = 历史行为。该 ratio 只作用于激活, 不改权重上限。
    act_clip_ratio=1.0,
    # 逐层激活 clip 比例 {层名: ratio}; 未覆盖的层回落 act_clip_ratio。
    # 依据 PTQ per-layer MSE 搜索 (logs/q4_act_clip_ratio.json), 均值 0.412, conv1 0.9。
    act_clip_ratio_map=None,
    # 不量化激活的层(权重仍量化)。逐层灵敏度: conv1 单层 w4a4 掉 2.83pt, 其余 ≤0.66pt。
    act_bypass_layers=None,
    # 跨通道均衡(CLE)强度, 0=关。把 conv 权重按输出通道缩放到同一量级, BN 的
    # running_mean/var 同步补偿(前向等价, FP32 acc 不变)。效果: PTQ w4a4 标量 scale
    # 0.7841 -> 0.8234, 与 per-channel scale 的 0.8248 持平 -> 不必改 GETA 参数化。
    weight_equalize=0.0,
    t_clip=(0.1, 4.0),
)

# 第3章蒸馏开关组: 由 yaml 的 distill 块解析而来; None 表示本次运行不启用蒸馏
DISTILL_CFG = None
# 运行时实例: 真正执行三项损失/约束的对象; 只在 joint 段挂载
DISTILL_RUNTIME = None
# I5 有效秩探针(只读): 由 distill.diagnostics.effective_rank 装配, 默认关闭
_REFF_STATE = {"on": False, "every": 50, "p_star": 0.9, "path": "", "last": None}


# Baseline: 硬投影, 关闭 RCAJS 自适应 / MCSS / DGD
BASELINE_OVERRIDE = dict(
    phi_b_threshold=1.0,        # 永不触发位宽自适应 (走原始固定 bit_reduction)
    phi_a_threshold=1.0,        # 激活位宽同样永不触发, 保持纯 GETA
    beta_p=0.0,                 # exp(-0*Δ)=1, 退化为无 Lagrangian 自适应
    kappa=0.0,                  # 关闭 MCSS
    diffusion_noise_init=0.0,   # 关闭 DGD
    diffusion_noise_ratio=0.0,
    # W 是两边共用的 MCSS 窗口, 语义上不属于"关断项", 但 build_optimizer 的
    # 日志快照会读 cfg["W"], 缺 key 会让 baseline 在构造优化器时直接 KeyError。
    W=PAPER_DEFAULTS["W"],
)


def set_seed(seed, deterministic=False, benchmark=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # 旧注释"benchmark 只影响 kernel 选择, 不改变数值结果"是错的: cudnn 会在
        # implicit-gemm 与 winograd 之间按实测耗时切换, 两者求和顺序不同 -> 同 seed
        # 两次运行的数值会分叉。实测(0.4+8bit, 同配置两跑): ep1-35 的 val 中位偏差
        # 0.88pt、最大 1.8pt, 并在 ep36 的 commit 事件上分别"崩 / 不崩"(13.9pt)。
        # 对照实验要可比, 默认固定 kernel 选择; 需要极致速度时 --cudnn-benchmark 显式打开。
        torch.backends.cudnn.benchmark = bool(benchmark)


def _seed_worker(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


# ===========================================================================
# 数据加载
# ===========================================================================
class _RandomDataset(torch.utils.data.Dataset):
    """随机数据 Dataset (验证代码链路, 不需 CIFAR-10)"""
    def __init__(self, n=1000, img_size=32, num_classes=10):
        self.n, self.img_size, self.nc = n, img_size, num_classes
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return torch.randn(3, self.img_size, self.img_size), \
               torch.randint(0, self.nc, (1,)).item()


class _CIFAR10Local(torch.utils.data.Dataset):
    """从已解压的 cifar-10-batches-py/ 读数据, 绕过 torchvision MD5 校验。
    数据格式与 torchvision.datasets.CIFAR10 完全一致。"""
    base_folder = "cifar-10-batches-py"
    train_list = [["data_batch_1", "c99cafc152244af753f735de7fcd631b"],
                  ["data_batch_2", "d4bba439e000b95fd0a6bcebfdb3a6b7"],
                  ["data_batch_3", "54ebd649f8a9f4c2b3b3a0d1e6a2c7a3"],
                  ["data_batch_4", "54ebd649f8a9f4c2b3b3a0d1e6a2c7a3"],
                  ["data_batch_5", "54ebd649f8a9f4c2b3b3a0d1e6a2c7a3"]]
    test_list = [["test_batch", "40351d587109b95175f000aff129a6dd"]]

    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        import pickle
        data, targets = [], []
        files = self.train_list if train else self.test_list
        for fn, _ in files:
            fpath = os.path.join(root, self.base_folder, fn)
            if not os.path.exists(fpath):
                raise RuntimeError(f"{fpath} 不存在, 请先准备 CIFAR-10 数据")
            with open(fpath, 'rb') as f:
                entry = pickle.load(f, encoding='latin1')
            data.append(entry['data'])
            targets.extend(entry['labels'])
        self.data = np.vstack(data).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets = targets

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.fromarray(self.data[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


class _FastCIFARLocal(torch.utils.data.Dataset):
    """Tensor 版 CIFAR-10 (与 _CIFAR10Local 数据完全一致)。

    一次性把 5 个 batch 读进 uint8 tensor, 用 torch 算子做 pad+crop / flip 增强,
    避免逐张 PIL 解码。实测把数据加载从 ~60s/epoch 降到 ~0, 100 epoch 实验
    从 2.3h 压到 20min 量级。增强语义对齐 torchvision:
        RandomCrop(32, padding=4)  -> F.pad(4, 常数 0) + 随机偏移裁剪
        RandomHorizontalFlip()     -> 50% 概率沿宽度翻转
    """

    base_folder = "cifar-10-batches-py"
    train_list = [["data_batch_1"], ["data_batch_2"], ["data_batch_3"],
                  ["data_batch_4"], ["data_batch_5"]]
    test_list = [["test_batch"]]

    _mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    _std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)

    def __init__(self, root, train=True, augment=False,
                 mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010),
                 crop_padding=4, hflip=True):
        import pickle
        self.mean_t = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
        self.std_t = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)
        self.crop_padding = int(crop_padding)
        self.hflip = bool(hflip)
        data, targets = [], []
        files = self.train_list if train else self.test_list
        for (fn,) in files:
            fpath = os.path.join(root, self.base_folder, fn)
            if not os.path.exists(fpath):
                raise RuntimeError(f"{fpath} 不存在, 请先准备 CIFAR-10 数据")
            with open(fpath, "rb") as f:
                entry = pickle.load(f, encoding="latin1")
            data.append(np.asarray(entry["data"], dtype=np.uint8))
            targets.extend(entry["labels"])
        flat = np.vstack(data).reshape(-1, 3, 32, 32)
        self.data = torch.from_numpy(flat)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        x = self.data[idx].float().div_(255.0)
        x = (x - self.mean_t) / self.std_t
        if self.augment:
            p = self.crop_padding
            if p > 0:
                x = torch.nn.functional.pad(x, (p, p, p, p))
                i = int(torch.randint(0, 2 * p, (1,)))
                j = int(torch.randint(0, 2 * p, (1,)))
                x = x[:, i:i + 32, j:j + 32]
            if self.hflip and torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
        return x, int(self.targets[idx])


def _stratified_subset(ds, n):
    """ImageFolder 按类名排序 => 等间隔抽样天然按类别均衡, 不会只取前几个类。"""
    if not n or n >= len(ds):
        return ds
    step = max(1, len(ds) // int(n))
    idx = list(range(0, len(ds), step))[:int(n)]
    return torch.utils.data.Subset(ds, idx)


def get_dataloaders(data_dir, batch_size=128, num_workers=4, seed=1,
                    random_data=False, fast=True,
                    norm_mean=(0.4914, 0.4822, 0.4465),
                    norm_std=(0.2023, 0.1994, 0.2010),
                    crop_padding=4, hflip=True, eval_batch_size=256,
                    dataset="cifar10", img_size=32,
                    train_subset=0, eval_subset=0):
    import torchvision.transforms as T
    if random_data:
        _log("DATA", f"使用随机数据验证链路 (img_size={img_size})")
        g = torch.Generator().manual_seed(seed)
        trainloader = DataLoader(_RandomDataset(1000, img_size=img_size),
                                 batch_size=batch_size,
                                 shuffle=True, num_workers=2, drop_last=True,
                                 worker_init_fn=_seed_worker, generator=g)
        testloader = DataLoader(_RandomDataset(200, img_size=img_size),
                                batch_size=eval_batch_size,
                                shuffle=False, num_workers=2,
                                worker_init_fn=_seed_worker)
        return trainloader, testloader

    if dataset == "imagenet":
        from torchvision.datasets import ImageFolder
        tr_root = os.path.join(data_dir, "train")
        va_root = os.path.join(data_dir, "val")
        for r in (tr_root, va_root):
            if not os.path.isdir(r):
                raise RuntimeError(f"{r} 不存在, 请先准备 ImageNet (train/val 两个 synset 子目录)")
        mean, std = tuple(norm_mean), tuple(norm_std)
        train_tf = T.Compose([
            T.RandomResizedCrop(img_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(), T.Normalize(mean, std)])
        test_tf = T.Compose([
            T.Resize(int(round(img_size * 256.0 / 224.0))),
            T.CenterCrop(img_size),
            T.ToTensor(), T.Normalize(mean, std)])
        tr_full = ImageFolder(tr_root, transform=train_tf)
        va_full = ImageFolder(va_root, transform=test_tf)
        if tr_full.classes != va_full.classes:
            raise RuntimeError("train/val 的 synset 目录顺序或类别不一致, 请先核对目录")
        trainset = _stratified_subset(tr_full, train_subset)
        testset = _stratified_subset(va_full, eval_subset)
        _log("DATA", f"ImageNet 类别={len(tr_full.classes)} "
                     f"train={len(trainset)}/{len(tr_full)} "
                     f"val={len(testset)}/{len(va_full)} img={img_size}")
        g = torch.Generator().manual_seed(seed)
        trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                                 num_workers=num_workers, pin_memory=True,
                                 drop_last=True, worker_init_fn=_seed_worker,
                                 persistent_workers=num_workers > 0,
                                 prefetch_factor=4 if num_workers > 0 else None,
                                 generator=g)
        # eval loader 不能 persistent: 首期 eval 会拉起 N 个 worker 并常驻,
        # 与 train 的 N 个 worker 叠加(20 核机器上 20 个进程), 抢 CPU 后
        # GETA 的 Python 侧 opt.step 骤慢(实测 ep1 192s -> ep2 921s)。
        # 评估只有 8 批, 4 worker 足够, 且允许退出。
        _eval_workers = min(4, int(num_workers)) if num_workers else 0
        testloader = DataLoader(testset, batch_size=eval_batch_size, shuffle=False,
                                num_workers=_eval_workers, pin_memory=True,
                                worker_init_fn=_seed_worker,
                                persistent_workers=False,
                                prefetch_factor=2 if _eval_workers > 0 else None)
        return trainloader, testloader

    if fast:
        trainset = _FastCIFARLocal(data_dir, train=True, augment=True,
                                   mean=norm_mean, std=norm_std,
                                   crop_padding=crop_padding, hflip=hflip)
        testset = _FastCIFARLocal(data_dir, train=False, augment=False,
                                  mean=norm_mean, std=norm_std)
        _log("DATA", f"CIFAR-10(tensor) train={len(trainset)} test={len(testset)}")
        g = torch.Generator().manual_seed(seed)
        trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=True, drop_last=True,
                                 generator=g)
        testloader = DataLoader(testset, batch_size=eval_batch_size, shuffle=False,
                                num_workers=0, pin_memory=True)
        return trainloader, testloader

    mean = tuple(norm_mean)
    std = tuple(norm_std)
    aug = []
    if hflip:
        aug.append(T.RandomHorizontalFlip())
    if crop_padding > 0:
        aug.insert(0, T.RandomCrop(img_size, padding=crop_padding))
    train_tf = T.Compose(aug + [T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    trainset = _CIFAR10Local(data_dir, train=True, transform=train_tf)
    testset = _CIFAR10Local(data_dir, train=False, transform=test_tf)
    _log("DATA", f"CIFAR-10(PIL) train={len(trainset)} test={len(testset)}")
    g = torch.Generator().manual_seed(seed)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True,
                             drop_last=True, worker_init_fn=_seed_worker,
                             persistent_workers=num_workers > 0,
                             prefetch_factor=4 if num_workers > 0 else None,
                             generator=g)
    testloader = DataLoader(testset, batch_size=eval_batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            worker_init_fn=_seed_worker)
    return trainloader, testloader


# ===========================================================================
# 模型构建
# ===========================================================================
# arch 名 -> 默认规格。num_classes/img_size 可被 CLI 覆盖, 但覆盖值会写进日志,
# 免得"用 10 类权重跑 1000 类"这种错配静默通过。
MODEL_ZOO = {
    # ---- CIFAR 尺寸 (32x32) ----
    "resnet20":          dict(family="cifar",    num_classes=10,   img_size=32,  norm="cifar"),
    "resnet56":          dict(family="cifar",    num_classes=10,   img_size=32,  norm="cifar"),
    "vgg7":              dict(family="cifar",    num_classes=10,   img_size=32,  norm="cifar"),
    # ---- ImageNet 尺寸 (224x224) ----
    "resnet18_imagenet": dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
    "resnet50_imagenet": dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
    # torchvision 兜底(无需 pretrained 权重即可建骨架, 便于跨架构验证)
    "resnet18":          dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
    "resnet34":          dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
    "resnet50":          dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
    "vgg16_bn":          dict(family="imagenet", num_classes=1000, img_size=224, norm="imagenet"),
}

NORM_PRESETS = {
    "cifar":    dict(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)),
    "imagenet": dict(mean=(0.485, 0.456, 0.406),  std=(0.229, 0.224, 0.225)),
}


def model_spec(model_name, num_classes=None, img_size=None):
    """查表得到该 arch 的 (num_classes, img_size, norm 预设), 显式传值优先。"""
    if model_name not in MODEL_ZOO:
        raise ValueError(f"Unknown model: {model_name}; 可选 {sorted(MODEL_ZOO)}")
    spec = dict(MODEL_ZOO[model_name])
    if num_classes:
        spec["num_classes"] = int(num_classes)
    if img_size:
        spec["img_size"] = int(img_size)
    return spec


# ---- 主干构造注册表 ----
# 新增架构三步: ①写一个 builder(num_classes)->nn.Module ②在 _BACKBONE_BUILDERS 加一行
# ③在 MODEL_ZOO 加元数据(num_classes/img_size/norm)。不再需要动 if 链。
# torchvision 名字(如 "resnet34")不必注册, 兜底分支按 getattr 构建。
def _mk_resnet20(nc):
    from sanity_check.backends.resnet20_cifar10 import ResNet20, BasicBlock
    return ResNet20(BasicBlock, [3, 3, 3], num_classes=nc)


def _mk_resnet56(nc):
    from sanity_check.backends.resnet20_cifar10 import ResNet20, BasicBlock
    return ResNet20(BasicBlock, [9, 9, 9], num_classes=nc)


def _mk_vgg7(nc):
    from sanity_check.backends.vgg7 import VGG7_BN
    return VGG7_BN(vgg_cfg=[128, 128, "M", 256, 256, "M", 512, 512, "M"],
                   num_classes=nc, batch_norm=True)


def _mk_resnet18_imagenet(nc):
    from sanity_check.backends.resnets_imagenet import ResNet, BasicBlock
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=nc)


def _mk_resnet50_imagenet(nc):
    from sanity_check.backends.resnets_imagenet import ResNet, Bottleneck
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=nc)


_BACKBONE_BUILDERS = {
    "resnet20": _mk_resnet20,
    "resnet56": _mk_resnet56,
    "vgg7": _mk_vgg7,
    "resnet18_imagenet": _mk_resnet18_imagenet,
    "resnet50_imagenet": _mk_resnet50_imagenet,
}


def register_backbone(name, builder):
    """外部架构接入点: register_backbone("mine", fn) 后 _build_backbone 就能建。

    注意 --model 的 choices 来自 MODEL_ZOO, 所以要同时把元数据写进 MODEL_ZOO,
    否则 argparse 阶段就会被拒(有意为之: 不允许"能建但不知道 num_classes/img_size")。
    """
    _BACKBONE_BUILDERS[str(name)] = builder
    return builder


def _build_backbone(model_name, num_classes):
    fn = _BACKBONE_BUILDERS.get(model_name)
    if fn is not None:
        return fn(num_classes)
    import torchvision.models as tvm
    tv = getattr(tvm, model_name, None)
    if tv is None:
        raise ValueError(
            f"Unknown model: {model_name}; 已注册 {sorted(_BACKBONE_BUILDERS)}, "
            "torchvision 兜底也没找到同名构造")
    return tv(weights=None, num_classes=num_classes)
# ===========================================================================
# 量化模式归一化
#   quant_mode 只允许三种语义: weight_and_activation / weight_only / none。
#   历史 bug: 只有前两种被识别, 写 none 时 want_quant=False 而 defer_quant 也 False,
#   于是 build_model(quantize=not defer_quant=True) 里"非 weight_only"一律落到
#   WEIGHT_AND_ACTIVATION 分支 —— 配置写"不量化"实际跑的是权重量化+激活量化,
#   而且日志里还印着 none, 完全静默(11-27 纯剪枝臂踩到)。
#   现在: none 走真 FP32 模型, 量化参数一个都不建, joint 段只剪枝。
# ===========================================================================
_QUANT_OFF_ALIASES = {"none", "off", "no", "fp", "fp32", "disable", "disabled", "false", "0"}


def normalize_quant_mode(raw):
    """把 quant_mode 归一成三种合法语义; 未知值直接中止, 不再静默降级。"""
    m = str(raw if raw is not None else "").strip().lower()
    if m in _QUANT_OFF_ALIASES:
        return "none"
    if m in ("weight_only", "weight", "w"):
        return "weight_only"
    if m in ("weight_and_activation", "weight+activation", "w+a", "wa"):
        return "weight_and_activation"
    raise SystemExit(
        f"[QUANT] 未知 quant_mode={raw!r}; 合法值: none|weight_only|weight_and_activation")


def build_model(model_name, device, quant_mode="weight_and_activation",
                quantize=True, num_classes=None, img_size=None):
    """quantize=False 时只建全精度模型, 供"热身阶段不做量化"的流程使用。"""
    spec = model_spec(model_name, num_classes, img_size)
    nc, sz = spec["num_classes"], spec["img_size"]
    model = _build_backbone(model_name, nc)
    dummy = torch.rand(1, 3, sz, sz)
    if quantize:
        qm = (QuantizationMode.WEIGHT_ONLY if quant_mode == "weight_only"
              else QuantizationMode.WEIGHT_AND_ACTIVATION)
        model = model_to_quantize_model(model, quant_mode=qm)
    model = model.to(device)
    return model, dummy


# ===========================================================================
# 优化器构建
# ===========================================================================

def _calibrate_act_quant(model, loader, batches=8, tag="QUANT", ratio=1.0,
                         ratio_map=None):
    """按真实前向重设激活量程。

    initialize_quant_layer 只有权重信息, quant_mode=W+A 时把"权重的 max"当激活量程,
    而激活幅度通常大 1~2 个数量级 -> SymQuantizerLinear.forward 里大面积饱和。
    resnet20 实测: 仅量化(零剪枝) 89.67% -> 10.00%, 10000 张图全判成同一类。
    这里用 FP32 激活跑少量 batch 量出每层 |x| 的 max, 重设 q_m_act / d_quant_act。
    """
    try:
        from only_train_once.quantization.quant_model import calibrate_activation_quant
        r = calibrate_activation_quant(model, loader, num_batches=int(batches),
                                       num_bits=16, clip_ratio=float(ratio),
                                       clip_ratio_map=ratio_map)
        if r:
            v = sorted(r.values(), key=lambda d: d["act_absmax"])
            _log(tag, f"激活量程校准(clip_ratio={ratio:g}): {len(r)} 层, "
                      f"act_absmax ∈ [{v[0]['act_absmax']:.4f}, "
                      f"{v[-1]['act_absmax']:.4f}]")
        else:
            _log(tag, "激活量程校准: 没有采到激活幅度(量程仍为权重尺度)")
        return r
    except Exception as e:                       # 校准不该把训练打断, 但要吼一声
        _log(tag, f"激活量程校准失败({type(e).__name__}: {e}); "
                  f"继续用权重尺度初始化, 激活会被大面积饱和")
        return {}


def _equalize_channels(model, alpha=1.0):
    """跨通道均衡(CLE): conv 权重按输出通道缩放 s_c, BN 的 running_mean/var 补偿 s_c/s_c²。

    前向严格等价(FP32 acc 不变), 目的是让"每层一个标量量化步长"不再被少数大通道绑架。
    只处理 conv 紧跟 BN 的对(resnet 的 conv-bn-relu 结构), shortcut 的 conv-bn 同样适用。
    """
    mods = list(model.named_modules())
    done = 0
    s_lo, s_hi = 1e9, 0.0
    for i, (name, m) in enumerate(mods):
        if not isinstance(m, nn.Conv2d):
            continue
        nxt = mods[i + 1][1] if i + 1 < len(mods) else None
        if not isinstance(nxt, nn.BatchNorm2d):
            continue
        if m.weight.shape[0] != nxt.num_features:
            continue
        wmax = m.weight.detach().abs().amax(dim=(1, 2, 3))
        if float(wmax.min()) <= 1e-8:
            continue
        target = float(wmax.mean())
        s_vec = (target / wmax).pow(float(alpha)).view(-1)
        m.weight.data *= s_vec.view(-1, 1, 1, 1)
        if m.bias is not None:
            m.bias.data *= s_vec
        nxt.running_mean *= s_vec
        nxt.running_var *= s_vec ** 2
        done += 1
        s_lo = min(s_lo, float(s_vec.min()))
        s_hi = max(s_hi, float(s_vec.max()))
    if done:
        _log("QUANT", f"跨通道均衡(CLE): {done} 个 conv-bn 对, alpha={alpha:g}, "
                      f"缩放系数 ∈ [{s_lo:.3f}, {s_hi:.3f}] (前向等价, FP32 acc 不变)")
    else:
        _log("QUANT", "[WARN] 跨通道均衡: 没找到 conv 紧跟 BN 的结构, 未做任何改动")


def _apply_act_bypass(model, layers):
    """把 layers 里列出的层标成"跳过激活量化"(权重照常量化)。"""
    if not layers:
        return
    ls = set(layers)
    hit = 0
    for name, m in model.named_modules():
        if hasattr(m, "act_bypass"):
            m.act_bypass = name in ls
            hit += 1
            if m.act_bypass:
                _log("QUANT", f"激活量化例外: {name}")
    _log("QUANT", f"激活量化例外层 {sorted(ls)} -> 命中 {hit} 个量化层, "
                  f"其中 {sum(1 for n, m in model.named_modules() if getattr(m, 'act_bypass', False))} 层生效")


_QREFIT_ON = ("weight", "on", "mse", "true", "1")


def _cap_for_scale(name, kind="weight"):
    """该层的位宽上限（把重校准得到的 d 夹回合法区间）。

    键匹配与优化器 GETA._bit_cap_of 保持**精确层名**（同一套模块名: "conv1" /
    "layer1.0.conv1"）。历史实现用 `name == k or name.endswith("." + k)`，
    于是表里一个 "conv1" 会连带命中 layer1/2/3 的 conv1，qm_refit 开/关时
    同一位宽表算出两套上限（2026-11-30 实测 layer1.0.conv1: opt=4, qrefit=8）。
    """
    mode = str(PAPER_DEFAULTS.get("bit_cap_mode", "off") or "off").lower()
    key = "bit_cap_map" if kind == "weight" else "bit_cap_map_act"
    mx = "max_bit_wt" if kind == "weight" else "max_bit_act"
    base = int(PAPER_DEFAULTS.get(mx, 4) or 4)
    if mode != "per_layer":
        return base
    m = dict(PAPER_DEFAULTS.get(key) or {})
    if name in m:
        return min(int(m[name]), base)
    _def = PAPER_DEFAULTS.get("bit_cap_default")
    _def = base if _def is None else int(_def)
    return min(_def, base)


def _q_mse(w, d, q_m):
    d = float(d)
    if d <= 1e-8:
        return float("inf")
    qmax = max(1.0, round(q_m / d))
    r = d * torch.clamp(torch.round(w / d), -qmax, qmax) - w
    return float((r * r).mean())


def _qm_refit_step(model, ep, mode):
    """每期把 per-layer 权重步长按 MSE 解析重校准（qm_refit 关闭时是空操作）。

    动机: 步长的 STE 梯度只有 -g*(w-q*d)/d 一个通道（主梯度 dL/dw 恒等于 1，量化噪声全盲），
    残差项符号逐元素交替、期望近零，GD 学出来的 d 更接近噪声而非估计。
    这里直接解 min_d || d*clamp(round(w/d), +-qmax) - w ||^2:
    先按 bit 栅格铺点、再在最优点附近做乘子细化；代价约 20 层 * 20 次元素级运算/期。
    """
    if str(PAPER_DEFAULTS.get("qm_refit", "off") or "off").lower() not in _QREFIT_ON:
        return 0
    lo_bit = max(int(PAPER_DEFAULTS.get("min_bit_wt", 4)), 2)
    span, n_ref = (0.70, 1.45), 16
    done, rel = 0, []
    for name, m in model.named_modules():
        if not hasattr(m, "d_quant_wt") or not hasattr(m, "weight"):
            continue
        w = m.weight.detach().float()
        if not torch.isfinite(w).all():
            continue
        q_m = float(m.q_m_wt.detach().abs().reshape(-1)[0])
        if q_m <= 1e-8:
            continue
        cap = max(_cap_for_scale(name), lo_bit)
        lo = q_m / (2 ** (cap - 1) - 1)
        hi = q_m / (2 ** (lo_bit - 1) - 1)
        best_d, best_e = None, float("inf")
        for b in range(lo_bit, cap + 1):
            d = min(max(q_m / (2 ** (b - 1) - 1), lo), hi)
            e = _q_mse(w, d, q_m)
            if e < best_e:
                best_d, best_e = d, e
        if best_d is None:
            continue
        for s in torch.linspace(span[0], span[1], n_ref).tolist():
            d = min(max(best_d * s, lo), hi)
            e = _q_mse(w, d, q_m)
            if e < best_e:
                best_d, best_e = d, e
        m.d_quant_wt.data.fill_(float(best_d))
        done += 1
        rel.append(best_e / (float((w * w).mean()) + 1e-12))
    if done:
        _log("QREFIT", "ep%d 权重步长按 MSE 重校准 %d 层, rel_mse %.4f~%.4f (STE 退出 d 更新)"
                       % (ep + 1, done, min(rel), max(rel)))
    return done


_QP_SNAP = {}


def _log_qparam(opt, mode, ep, tag=""):
    """[QPARAM] 每期量化参数漂移: q_m_wt / q_m_act / d_quant_wt 的跨层均值。

    动机: 4bit 的"可学量程"若实际不更新, 那 clip 区间 0.35~0.55 不敏感就不是巧合
    而是死参数(STE 只把 q_m 梯度给 |x|>q_m 的元素, 长尾占比小 -> 步长可能小到看不见)。
    这里给跨层均值 + 相对首期的漂移; 逐层细节留给 debug 档。
    关闭时直接 return, 不进入任何张量运算或字符串拼接。
    """
    from only_train_once.utils.log_switches import on
    if not on("qparam"):
        return
    acc = {"q_m_wt": [], "q_m_act": [], "d_quant_wt": [], "q_m_act_max": []}
    for g in getattr(opt, "param_groups", []) or []:
        names = g.get("p_names") or []
        params = g.get("params") or []
        if len(names) != len(params):
            continue
        for n, p in zip(names, params):
            if not isinstance(n, str):
                continue
            for k in ("q_m_wt", "q_m_act", "d_quant_wt"):
                if n.endswith(k):
                    v = p.detach().float()
                    acc[k].append(float(v.mean()) if v.numel() else 0.0)
                    if k == "q_m_act":
                        acc["q_m_act_max"].append(float(v.max()) if v.numel() else 0.0)
    if not acc["q_m_wt"] and not acc["q_m_act"]:
        return

    def _m(k):
        v = acc[k]
        return sum(v) / len(v) if v else float("nan")

    now = {k: _m(k) for k in ("q_m_wt", "q_m_act", "d_quant_wt")}
    first = _QP_SNAP.setdefault(mode, dict(now))
    dr = {k: (now[k] / first[k] - 1.0) if first[k] else float("nan") for k in now}
    _log("QPARAM", f"{mode}{(' ' + tag) if tag else ''} ep{ep} "
                   f"qm_wt={now['q_m_wt']:.4f} qm_act={now['q_m_act']:.4f} "
                   f"(max {max(acc['q_m_act_max']) if acc['q_m_act_max'] else 0:.2f}) "
                   f"d_wt={now['d_quant_wt']:.2e} "
                   f"| drift% qm_wt={100*dr['q_m_wt']:+.2f} qm_act={100*dr['q_m_act']:+.2f} "
                   f"(n={len(acc['q_m_wt'])}/{len(acc['q_m_act'])})")


def build_optimizer(model, dummy, device, mode, joint_epochs, log_dir,
                    variant="adam", lr=1e-3, lr_quant=1e-3, weight_decay=1e-4,
                    first_momentum=None,
                    importance_criteria="default", projection_periods=1,
                    projection_steps=1, pruning_steps=1):
    """mode: 'baseline' | 'daco'
    joint_epochs: 用于设置 pruning_periods (每 epoch 做一次剪枝调度, 渐进压缩)

    注意 variant: GETA 的量化参数梯度是对整个 tensor 求和, 量级可达 1e9,
    必须有自适应缩放才能稳定。这条由 base_optimizer 的混合模式兜住: 主 variant
    取 sgd 时, 量化参数(d_quant/t_quant/q_m)自动走 adam 的 m/sqrt(v) 归一化
    (base_optimizer.py:50-57, 开关 OTO_QUANT_ADAM 默认开)。实测 sgd lr0.01
    全流程 76 期无爆炸、bit 9.86->8.18 正常降档。所以"sgb 会炸"的旧结论已过时,
    只有把 OTO_QUANT_ADAM 关掉走纯 sgd 才会炸。
    """
    # fixed_bit_wt: 把权重位宽钉死, 不参与 bit_reduction / phi_b 降档。
    # 做法是同时把 min/max_bit_wt 设为同一个值: GETA 的 d_quant clamp
    # 上下界都由这两个值算, 相等时位宽无法再变; bit_reduction 置 0 只是
    # 让 train.py 的 phi 调度器也没有可降的空间。
    fixed_bit = PAPER_DEFAULTS.get("fixed_bit_wt")
    if fixed_bit is not None:
        fixed_bit = int(fixed_bit)
        if not (2 <= fixed_bit <= 16):
            raise ValueError(f"compression.fixed_bit_wt 必须在 [2,16], got {fixed_bit}")
        # 2026-11-30 审计(3.x)：原先这里读 `cfg`/`p`，但 build_optimizer 里两者都不存在
        # —— 只要配置写了 compression.fixed_bit_wt 就直接 UnboundLocalError 秒退
        # （真复现：tmp_decay_probe.yaml）。位宽车道开关已由 _apply_config 注入
        # PAPER_DEFAULTS，冲突直接抛 ValueError。
        _pm_this = str(PAPER_DEFAULTS.get("bit_cap_mode", "off") or "off").lower()
        if _pm_this == "per_layer":
            raise ValueError(
                "compression.fixed_bit_wt=%d 与 bit_cap_mode=per_layer 冲突: "
                "逐层车道会把位宽再钳到 bit_cap_default/bit_cap_map, "
                "实际不等于 %d bit。二选一: 要么删 fixed_bit_wt 用车道, "
                "要么 bit_cap_mode=off 用全局固定。" % (fixed_bit, fixed_bit))
        PAPER_DEFAULTS["min_bit_wt"] = fixed_bit
        PAPER_DEFAULTS["max_bit_wt"] = fixed_bit
        PAPER_DEFAULTS["bit_reduction"] = 0
        _log("CONFIG", f"fixed_bit_wt={fixed_bit}: 权重位宽锁定, "
                       f"min=max={fixed_bit}, bit_reduction=0")

    oto = OTO(model=model, dummy_input=dummy.to(device))
    params = dict(
        variant=variant,
        first_momentum=first_momentum,
        lr=lr,
        lr_quant=lr_quant,
        weight_decay=weight_decay,
        target_group_sparsity=PAPER_DEFAULTS["target_group_sparsity"],
        start_projection_step=0,
        projection_periods=projection_periods,
        projection_steps=projection_steps,
        start_pruning_step=0,
        pruning_periods=int(joint_epochs),  # 每 epoch 一次剪枝调度
        pruning_steps=pruning_steps,
        bit_reduction=PAPER_DEFAULTS["bit_reduction"],
        min_bit_wt=PAPER_DEFAULTS["min_bit_wt"],
        max_bit_wt=PAPER_DEFAULTS["max_bit_wt"],
        min_bit_act=PAPER_DEFAULTS["min_bit_act"],
        max_bit_act=PAPER_DEFAULTS["max_bit_act"],
        bit_schedule=PAPER_DEFAULTS.get("bit_schedule", "step"),
        importance_score_criteria=importance_criteria,
        verbose="True",
        device=device,
        log_dir=log_dir,
    )
    opt = oto.geta(**params)
    # 量化参数边界守卫: 默认 none, 与历史臂逐位一致
    opt.qm_guard = str(PAPER_DEFAULTS.get("qm_guard", "positive") or "positive")
    opt.qm_scale_ratio = float(PAPER_DEFAULTS.get("qm_scale_ratio", 0.5))
    _t_clip = PAPER_DEFAULTS.get("t_clip", (0.1, 4.0))
    opt.t_clip = (float(_t_clip[0]), float(_t_clip[1]))
    opt.bit_anneal_step = PAPER_DEFAULTS.get("bit_anneal_step")
    if str(PAPER_DEFAULTS.get("bit_cap_mode", "off") or "off").lower() == "per_layer":
        opt.bit_cap_mode = "per_layer"
        opt.bit_cap_default = PAPER_DEFAULTS.get("bit_cap_default")
        opt.bit_cap_map = dict(PAPER_DEFAULTS.get("bit_cap_map") or {})
        opt.bit_cap_map_act = dict(PAPER_DEFAULTS.get("bit_cap_map_act") or {})
        opt.bit_cap_drop_threshold = float(PAPER_DEFAULTS.get("bit_cap_drop_threshold", 2.0))
        opt.bit_cap_step = int(PAPER_DEFAULTS.get("bit_cap_step", 1))
        opt.bit_cap_floor = int(PAPER_DEFAULTS.get("bit_cap_floor", 2))
        opt.bit_cap_slow_layers = list(PAPER_DEFAULTS.get("bit_cap_slow_layers") or [])
        opt.bit_cap_slow_interval = int(PAPER_DEFAULTS.get("bit_cap_slow_interval", 4))
        opt.bit_cap_pin = bool(PAPER_DEFAULTS.get("bit_cap_pin", True))
        opt.bit_cap_floor_map = dict(PAPER_DEFAULTS.get("bit_cap_floor_map") or {})
        _log("QUANT", f"bit_cap_mode=per_layer default={opt.bit_cap_default} "
                      f"map={opt.bit_cap_map} drop_thr={opt.bit_cap_drop_threshold} "
                      f"step={opt.bit_cap_step} floor={opt.bit_cap_floor}")
    if opt.bit_anneal_step is not None:
        _log("QUANT", f"bit_anneal_step={opt.bit_anneal_step}: 每层位宽每期最多降 {opt.bit_anneal_step} bit")
    if opt.qm_guard != "none":
        _log("QUANT", f"qm_guard={opt.qm_guard} ratio={opt.qm_scale_ratio} "
                      f"t_clip=[{opt.t_clip[0]:.2f},{opt.t_clip[1]:.2f}]")

    cfg = BASELINE_OVERRIDE if mode == "baseline" else PAPER_DEFAULTS
    # --- DACO 特性注入: 原版框架(origin/main)没有这些属性, 需逐个探测 ---
    if hasattr(opt, "rcajs"):
        opt.rcajs.beta_p = cfg["beta_p"]
        opt.rcajs.phi_b_threshold = cfg["phi_b_threshold"]
        opt.diffusion_noise_init = cfg["diffusion_noise_init"]
        opt.diffusion_noise_ratio = cfg["diffusion_noise_ratio"]
        opt._mcss_smooth_factor = float(cfg["kappa"])
        opt._mcss_history_window = PAPER_DEFAULTS["W"]
        opt._mcss_kappa = float(cfg["kappa"])
        opt.score_norm = str(cfg.get("score_norm", "global") or "global")
        _log("DACO", f"RCAJS beta_p={cfg['beta_p']} "
                     f"phi_b={cfg['phi_b_threshold']} phi_a={cfg.get('phi_a_threshold')} "
                     f"| MCSS kappa={cfg['kappa']} W={cfg['W']} "
                     f"| DGD noise={cfg['diffusion_noise_init']} "
                     f"| score_norm={cfg.get('score_norm', 'global')}")
    else:
        _log("COMPAT", "原版框架: 无 RCAJS/MCSS/DGD, 走纯 GETA 行为")
    return oto, opt


def refresh_bit_layers(opt):
    bit_layers = {}
    for group in opt.param_groups:
        try:
            bit_layers.update(opt.get_bitwidth_dict(group))
        except (KeyError, TypeError, ValueError):
            continue
    opt.bit_layers = bit_layers
    # 2026-11-29 逐层/逐侧位宽落盘: 只在 bitdist 开关打开时输出。
    # 动机: 之前只有 [BITDIST] 的 avg/min/max, 从均值反推"cap 抬到 16 到底抬没抬"
    # 会出错(4.18 既可解释成 conv1=8, 也可能被误读成 16)。这里直接把每层
    # weight/act 各自的位宽打出来, 权重侧与激活侧分开看。
    try:
        from only_train_once.utils.log_switches import on as _on_bitper
        if _on_bitper("bitdist") and bit_layers:
            _segs = []
            for _k, _v in bit_layers.items():
                if not isinstance(_v, dict):
                    continue
                _segs.append("%s %.0f/%.0f" % (
                    _k, _v.get("weight") or 0, _v.get("activation") or 0))
            print("[BITPER] period=%s %s" % (
                getattr(opt, "curr_pruning_period", -1), " | ".join(_segs)), flush=True)
    except Exception:
        pass
    if hasattr(opt, "update_bit_caps"):
        opt.update_bit_caps(bit_layers)
    return bit_layers


def enforce_fixed_bit(opt, fixed_bit=None):
    """把每个量化层的 d_quant_wt 钉到 fixed_bit 对应的值。

    只靠 min_bit_wt=max_bit_wt 还不够: pruned conv/shortcut 的 q_m 在 step 内
    还会被更新, 个别层会在 clamp 之外留下 7.x bit。这里在每步 opt.step()
    之后按当前 q_m/t_quant 重算并覆盖 d_quant_wt, 保证日志和推理都是精确 8 bit。
    """
    if fixed_bit is None:
        return
    fixed_bit = int(fixed_bit)
    for group in opt.param_groups:
        names = group.get("p_names") or []
        params = group.get("params") or []
        for i, name in enumerate(names):
            if not name.endswith("d_quant_wt"):
                continue
            base = name[:-len("d_quant_wt")]
            q_idx = t_idx = None
            for j, other in enumerate(names):
                if other == base + "q_m_wt":
                    q_idx = j
                elif other == base + "t_quant_wt":
                    t_idx = j
            if q_idx is None:
                continue
            q_m = params[q_idx].data
            t_quant = params[t_idx].data if t_idx is not None else None
            d = opt._d_quant_helper(fixed_bit, q_m, t_quant)
            params[i].data.copy_(d)


def rcajs_phi_scheduler(opt, phi_b_threshold, bit_reduction, min_bit_wt,
                        phi_a_threshold=None, min_bit_act=2,
                        bit_drop_cap=None, bit_drop_interval=1):
    """渐进位宽收缩: 权重 (phi_b) 与激活 (phi_a) 各自独立触发。

    返回 (wt_triggered, act_triggered)。

    为什么激活也要收缩:
      max_bit_act 在 geta.py 里只在 __init__ 赋值一次, 之后没有任何地方下调;
      而 partial_projected_gradient_descent_step_range_act 用
      max_bit_act/min_bit_act 算 d_quant 的 clamp 上下界。所以只要不降
      max_bit_act, 激活位宽就会一直停在 11~12 bit, 与论文表里 A-Bit 5.13 差一倍以上,
      BOPs 压缩率会被 (32/a_bit) 这一项直接拖死。
    """
    bit_layers = refresh_bit_layers(opt)
    if not bit_layers:
        return False, False

    # --- 权重侧 phi_b ---
    wt_hit = False
    below, total = 0, 0
    for v in bit_layers.values():
        if isinstance(v, dict) and v.get("weight") is not None:
            total += 1
            if v["weight"] < opt.max_bit_wt - 1:
                below += 1
    ratio_wt = below / total if total else 0.0
    if total > 0 and ratio_wt > phi_b_threshold and opt.max_bit_wt > min_bit_wt:
        # 限速: 实测崩因是位宽单期骤降 >=1 bit(0.4+恒定8bit 不崩, 8.7->7.68 崩),
        # 见 docs/ANALYSIS_ACC_DROP.md 10:25。cap/interval 默认不启用, 只作保护旋钮。
        _step = int(bit_reduction)
        if bit_drop_cap is not None:
            _step = min(_step, max(1, int(bit_drop_cap)))
        _pid = int(getattr(opt, "curr_pruning_period", -1))
        _last = int(getattr(opt, "_bit_drop_last_period", -(10 ** 9)))
        if _pid - _last >= int(bit_drop_interval):
            # 走优化器侧的统一降档方法: 与内部 RCAJS 通道共享单期闸门,
            # 避免同一 epoch 被两条通道各扣一次(16->14->12 就是这么来的).
            _old = int(opt.max_bit_wt)
            if hasattr(opt, "_apply_bit_drop"):
                _prev_red = int(opt.bit_reduction)
                opt.bit_reduction = _step
                wt_hit = bool(opt._apply_bit_drop("train_sched"))
                opt.bit_reduction = _prev_red
            else:
                opt.max_bit_wt = max(_old - _step, int(min_bit_wt))
                wt_hit = True
            if wt_hit:
                opt._bit_drop_last_period = _pid
            else:
                _log("BIT", f"同 epoch 已降过档, 本步跳过 (max_bit_wt={opt.max_bit_wt}, 上一步 {_old})")
        elif int(bit_drop_interval) > 1:
            _log("BIT", "位宽降档被 interval 拦住: 距上次 %d 期 < %d" % (_pid - _last, int(bit_drop_interval)))

    # --- 激活侧 phi_a ---
    act_hit = False
    ratio_act = 0.0
    if phi_a_threshold is not None:
        below_a, total_a = 0, 0
        for v in bit_layers.values():
            if isinstance(v, dict) and v.get("activation") is not None:
                total_a += 1
                if v["activation"] < opt.max_bit_act - 1:
                    below_a += 1
        ratio_act = below_a / total_a if total_a else 0.0
        if (total_a > 0 and ratio_act > phi_a_threshold
                and opt.max_bit_act > min_bit_act):
            opt.max_bit_act = max(int(opt.max_bit_act) - int(bit_reduction),
                                  int(min_bit_act))
            act_hit = True

    # 每 epoch 一行, 供敏感性分析和排查 (φ 是否真的越过阈值)
    _log("PHI", f"n_wt={total} phi_wt={ratio_wt:.3f}/{phi_b_threshold} "
                f"max_wt={opt.max_bit_wt} cap={bit_drop_cap} iv={bit_drop_interval} | n_act={total_a if phi_a_threshold is not None else 0} "
                f"phi_act={ratio_act:.3f}/{phi_a_threshold} max_act={opt.max_bit_act}")

    return wt_hit, act_hit


def configure_training_schedule(opt, warmup_epochs, joint_epochs, steps_per_epoch,
                                prune_shape="linear", prune_floor=0.0,
                                prune_budget="rcajs", tag="",
                                prune_end_ratio=1.0, prune_layer_cap=0.0,
                                prune_size_bias=0.0):
    # 2026-11-30 审计(3.1/3.3): yaml 注入绕过 argparse 的 choices, 拼错会静默走另一条分支 ——
    # prune_budget 非 "fixed" 一律落进 rcajs 闭环, prune_shape 非 "cosine" 一律按线性摊。
    _pb = str(prune_budget or "fixed").strip().lower()
    if _pb not in ("fixed", "rcajs"):
        raise ValueError("prune_budget 只能是 fixed|rcajs, got %r" % (prune_budget,))
    prune_budget = _pb
    _ps = str(prune_shape or "linear").strip().lower()
    if _ps not in ("linear", "cosine"):
        raise ValueError("prune_shape 只能是 linear|cosine, got %r" % (prune_shape,))
    prune_shape = _ps
    _er = float(prune_end_ratio)
    if not (0.0 < _er <= 1.0):
        raise ValueError("prune_end_ratio 必须在 (0,1], got %r" % (prune_end_ratio,))
    opt.prune_budget = prune_budget   # "fixed"=纯GETA固定预算 / "rcajs"=DACO闭环
    # 每层已剪组比例上限(0=关): 50% 口径下深层会被压穿(f_in→0.88), 见 docs/ANALYSIS 48.
    opt.prune_layer_cap = float(prune_layer_cap or 0.0)
    # 通道尺寸偏置(0=关): 重要度按元素数 e^-beta 折价, 宽通道优先死 -> elem0 抬升
    opt.prune_size_bias = float(prune_size_bias or 0.0)
    start_step = warmup_epochs * steps_per_epoch
    joint_steps = max(1, joint_epochs * steps_per_epoch)
    opt.start_projection_step = start_step
    opt.start_pruning_step = start_step
    opt.pruning_steps = joint_steps
    opt.pruning_period_duration = max(1, joint_steps // max(opt.pruning_periods, 1))
    # 量化与剪枝同时进行: 位宽降档也铺在 joint 段里, 否则 projection_period_duration
    # 恒为 1(config 里 projection_steps=1), 一启用就把 max_bit_wt 一次砸到底。
    opt.projection_steps = joint_steps
    opt.projection_periods = max(1, int(opt.pruning_periods))
    opt.projection_period_duration = max(1, joint_steps // max(opt.projection_periods, 1))
    opt.diffusion_steps = joint_steps

    # ---- 剪枝预算数组 (累计取整, 保证最后一步刚好剪到 target) ----
    # 原实现是 active_num_redundant_groups[p] = target // periods (每期都向下取整),
    # ResNet-20 只有 448 个可剪组, target=0.5*448=224, periods=85 → 224//85=2,
    # 85 期只能剪 170 组 → 最终稀疏度 0.379, 永远到不了 0.5 (实测日志
    # "[DACO][PRUNE] requested=2 actual_pruned=2" 印证)。
    # 改为按累计目标取整再差分: cum_p = round(target * Σshape[:p+1]/Σshape),
    # arr[p] = cum_p - cum_{p-1} → 总和严格等于 target, 末期自动补齐。
    # shape="linear" 时 Σshape 按等权, 即每期 2/3 交替, 与原线性调度等价但不丢量。
    periods = int(getattr(opt, "pruning_periods", joint_epochs))
    target = int(getattr(opt, "target_num_redundant_groups", 0))
    if periods > 1 and target > 0:
        if prune_shape == "cosine":
            shape = [prune_floor + (1.0 - prune_floor)
                     * 0.5 * (1.0 + math.cos(math.pi * p / (periods - 1)))
                     for p in range(periods)]
        else:
            shape = [1.0] * periods
        # 提前结束: 只在前 keep 期投放预算, 其余期剪 0 => 末尾留恢复期。
        # prune_end_ratio=1.0 时行为与旧版完全一致(不改变任何历史实验口径)。
        if prune_end_ratio < 1.0 and periods > 1:
            keep = max(1, min(periods, int(round(periods * float(prune_end_ratio)))))
            shape = shape[:keep] + [0.0] * (periods - keep)
        total_shape = sum(shape)
        arr, prev = [], 0
        for p in range(periods):
            cum = int(round(target * sum(shape[:p + 1]) / total_shape))
            arr.append(cum - prev)
            prev = cum
        opt.active_num_redundant_groups = arr
        _log("SCHED", f"{tag} shape={prune_shape} budget={prune_budget} "
                      f"periods={periods} target_groups={target} "
                      f"(稀疏度 {target / max(opt.total_num_groups, 1):.3f}) "
                      f"前3期={arr[:3]} 中={arr[periods // 2]} 末3期={arr[-3:]} "
                      f"合计={sum(arr)} "
                      f"end_ratio={prune_end_ratio} " +
                      f"累计稀疏度={sum(arr) / max(opt.total_num_groups, 1):.4f}")


# ===========================================================================
# 训练 / 验证
# ===========================================================================
def train_one_epoch(model, opt, loader, criterion, device, epoch, scheduler,
                    runtime=None, progress=0.0, phase=None,
                    max_grad_norm=0.0, log_grad_every=0, amp=False,
                    bn_imm=None, commit_lr=None):
    # commit_lr: (scale, epochs)。commit 事件触发后连续 epochs 期把 lr 乘 scale。
    # 动机: V41 vs V39 显示 commit 期跌幅 ∝ commit 期 lr(≈1.1~1.2pt / 1e-3),
    # 压 lr 是目前唯一未被否证的补坑方向; 默认 (1.0, 0) 与历史逐位一致。
    # bn_imm: {loader, batches} 或 None。非空时, commit 事件当步立刻重估 BN
    # (旧实现只等到 epoch 末, commit 后最多一整期的 eval-BN 前向都是错的)。
    """单个 epoch。runtime 只在 joint 段生效(压缩进行中才有"教师"可谈)。

    max_grad_norm: 全局梯度范数裁剪, 0 = 关(默认, 与历史完全一致、零额外开销)。
        仓库此前没有任何 grad clip, 而 0.4+8bit 线的几次单期硬崩(probe ep28 tr 0.8495->0.4061、
        blockfix ep31 tr 0.7633->0.2468)都伴随同一期内 w_rel 0.16->21.8(max 1386)、
        BN running var 到 2.3e10 —— 典型"一步过大把权重推出可行域"。裁剪是最小成本的兜底。
    log_grad_every: >0 时每 N 步打一行 [DACO][GRAD](走 grad 日志开关, 关闭时不拼字符串)。
    amp: 只在 warmup 段(全精度模型)有效, 主权重仍是 fp32, 仅前向/反向走 fp16 autocast。
         量化段必须关: q_m 量级到 1e9、d_quant 到 1e-6, 超出 fp16 的 65504/5e-8,
         autocast 进去会 inf/下溢。调用方按 phase 传入。
    """
    # [DISTILL] 每 100 步的样本权重体检只在"真的加了蒸馏项"时才输出。
    # 三层全关的清洁臂里这些 sw_* 量没人看, 却是日志里最大的一块噪音(约 430 行/90 期);
    # 需要看时在 config debug.log 里写 distill: debug 强制打开。
    if runtime is not None and not _sw_debug():
        try:
            _d = runtime.cfg
            _rk = _d["decision"]["ref_kl"]
            _DIST_LOG_ON = bool(_d["decision"]["enabled"] or _d["feature"]["enabled"]
                                or _d["weight"]["enabled"]
                                or (_rk["enabled"] and float(_rk["beta"]) > 0.0))
        except Exception:
            _DIST_LOG_ON = True
    else:
        _DIST_LOG_ON = True
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    if _FANIN["on"] and not _FANIN["active"]:
        _FANIN["last_npr"] = len(getattr(opt, "pruned_group_idxes", []) or [])
    use_amp = bool(amp)
    scaler = torch.cuda.amp.GradScaler(enabled=True) if use_amp else None
    if use_amp:
        _log("AMP", f"ep{epoch} 启用 fp16 autocast (GradScaler, 主权重 fp32)")
    # 分项计时: GETA_PROFILE=1 时每 100 步打一行, 用来看清"耗时到底花在哪"。
    # 只在显式开启时同步 CUDA, 否则不付这个代价。
    use_prof = os.environ.get("GETA_PROFILE") == "1"
    # 审计 2.4b: grad_norm 抽样节奏(clip 关闭时生效), 逐步日志仍由 log_grad_every 控制
    _GN_EVERY = int(log_grad_every) if (log_grad_every and int(log_grad_every) > 0) else 20
    _GN_ACC.clear()
    prof = {k: 0.0 for k in ("data", "fwd", "extra", "bwd", "opt", "proj")}
    t_last = time.perf_counter()

    # timeline 采集: GETA_TIMELINE=<epoch> 时只在指定那一期采(wait 10 + warmup 5 + active 15 步),
    # 导出 chrome trace。profiler 自身会拖慢, 所以默认完全不采、也只采一个 epoch。
    _tl_ep = os.environ.get("GETA_TIMELINE", "").strip()
    _tl_path = None
    _tl_prof = None
    if _tl_ep and str(epoch) in [x.strip() for x in _tl_ep.split(",")]:
        _tl_path = os.environ.get("GETA_TIMELINE_PATH") or \
            os.path.join(os.getcwd(), "timeline_ep%d.json" % epoch)
        _tl_prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            schedule=torch.profiler.schedule(wait=10, warmup=5, active=15, repeat=1),
            on_trace_ready=lambda _p: _p.export_chrome_trace(_tl_path))
        _tl_prof.start()
        print("    [TIMELINE] ep%d 开始采集 -> %s" % (epoch, _tl_path), flush=True)

    # I1 蒸馏课程: 把"当前剪枝比例"递给蒸馏运行时, 让它按压缩进度门控蒸馏强度。
    # 每期取一次即可(剪枝比例按压缩周期变化, 不是逐步变化), 代价可以忽略。
    # 实际剪枝比例必须从 pruned_group_idxes / total_num_groups 算。
    # prune_budget=fixed 时 geta.py 的 fixed 分支不会更新 rca.js.current_sparsity
    # （它恒为 0.0），旧写法会让 decision.gate 永远看到 0 -> gate 永远不触发。
    _total_groups = int(getattr(opt, "total_num_groups", 0) or 0)
    _num_pruned = len(getattr(opt, "pruned_group_idxes", []))
    _sp_now = (_num_pruned / max(_total_groups, 1)) if _total_groups > 0 else None
    _compress = {"sparsity": _sp_now} if _sp_now is not None else None

    for bi, (X, y) in enumerate(loader):
        if use_prof:
            prof["data"] += time.perf_counter() - t_last
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        X, y = X.to(device), y.to(device)
        if use_amp:
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                out = model(X)
                loss = criterion(out, y)
        else:
            out = model(X)
            loss = criterion(out, y)
        stats = {}
        if use_prof:
            torch.cuda.synchronize()
            prof["fwd"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        # sample_w: 教师对样本损失加权。不加蒸馏项(监督学习已有真标签, logits KL
        # 是多余目标), 只把 T_hist 的投票一致率*学生缺口当样本权重, 重新加权监督 CE。
        # 权重批次均值已归一 1 -> 只改样本相对比例, 不改总 loss 尺度。
        if (runtime is not None and getattr(runtime, "ref_on", False)
                and getattr(runtime, "_ref_mode", "") == "sample_w"):
            _sw, _swst = runtime.sample_weights(X, y, out)
            stats.update(_swst)
            if _sw is not None:
                _ce_i = torch.nn.functional.cross_entropy(
                    out.float(), y, reduction="none")
                loss = (_sw * _ce_i).sum() / (_sw.sum() + 1e-6)
        if runtime is not None:
            # 三项里只有 decision/feature 是损失; weight 在 opt.step() 之后做投影。
            # 传带梯度的 out(而不是 detach), 让 ref 位复用主前向, 少跑一遍学生前向。
            extra, _st2 = runtime.extra_loss(X, y, out, compress=_compress, phase=phase)
            stats.update(_st2)
            if extra is not None:
                loss = loss + extra
        if use_prof:
            torch.cuda.synchronize()
            prof["extra"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        opt.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if use_prof:
            torch.cuda.synchronize()
            prof["bwd"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        # 梯度范数裁剪(默认关): 只在这里付一次全局范数计算, 关闭时整块被 if 短路。
        if use_amp and max_grad_norm > 0.0:
            scaler.unscale_(opt)
        if max_grad_norm > 0.0:
            # clip 打开的路径: clip_grad_norm_ 返回的是"裁剪前"的全局范数, 顺手留档, 零额外开销
            _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            _GN_ACC.append(float(_gn))
            if log_grad_every and bi % int(log_grad_every) == 0:
                stats["grad_norm"] = float(_gn)
                _log("GRAD", "[DACO][GRAD] ep%d step%d grad_norm=%.4f clip=%.1f" %
                     (epoch, bi, float(_gn), float(max_grad_norm)))
        elif bi % _GN_EVERY == 0:
            # clip 关闭: 按 _GN_EVERY 抽样算一次全局范数(默认 20 步一次, resnet20 约 1ms),
            # 只为回答"这期梯度有没有跑飞", 不参与任何决策。
            _gn = 0.0
            for _gp in model.parameters():
                if _gp.grad is not None:
                    _gn += float(_gp.grad.detach().pow(2).sum())
            _gn = _gn ** 0.5
            _GN_ACC.append(_gn)
            if log_grad_every and bi % int(log_grad_every) == 0:
                stats["grad_norm"] = _gn
                _log("GRAD", "[DACO][GRAD] ep%d step%d grad_norm=%.4f (no clip)" %
                     (epoch, bi, _gn))
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        enforce_fixed_bit(opt, PAPER_DEFAULTS.get("fixed_bit_wt"))
        # --- [FANIN] commit 当步开探针, 采 K 步后单次重标定(关闭时零开销) ---
        if _FANIN["active"]:
            _FANIN["cnt"] += 1
            _FANIN["left"] -= 1
            if _FANIN["left"] <= 0:
                fanin_probe_finish(model)
        if _FANIN["on"]:
            _fanin_npr = len(getattr(opt, "pruned_group_idxes", []) or [])
            if _fanin_npr > _FANIN["last_npr"] and not _FANIN["active"]:
                _FANIN["last_npr"] = _fanin_npr
                fanin_probe_begin(model)
        # 修复(15:30): commit(通道置零)落下的一瞬间, BN running stats 就失配了;
        # 旧实现把重估推迟到 epoch 末, 于是 commit 后最多一整期里 eval-BN 前向
        # 全是错的(V7 实测: 训练内 all_wrong 0.85, 同一 ckpt 重估后离线仅 0.13)。
        # 蒸馏的 reward 正落在这个窗口 -> 决策层在优化噪声。这里改为事件触发。
        # commit 事件(结构真的变了) -> 记下 lr 冷却窗口, 给存活通道一个低步长修复期
        if getattr(opt, "_bn_recalib_needed", False) and commit_lr and commit_lr[1] > 0:
            opt._commit_lr_until = epoch + int(commit_lr[1])
            if float(commit_lr[0]) != 1.0 and not getattr(opt, "_commit_lr_active", False):
                for _g in opt.param_groups:
                    _g["lr"] = _g["lr"] * float(commit_lr[0])
                opt._commit_lr_active = True
                _log("LRDN", "ep%d commit -> lr×%.2f 起效, 持续到 ep%d (到期除回)"
                     % (epoch, float(commit_lr[0]), int(opt._commit_lr_until)))
        if bn_imm is not None and getattr(opt, "_bn_recalib_needed", False):
            _t_bn = time.perf_counter()
            try:
                _n_bn = reset_bn_stats(model, bn_imm["loader"], device,
                                       batches=int(bn_imm["batches"]))
                opt._bn_recalib_needed = False
                _log("BN", "ep%d step%d commit 后立即重估(%d/%d batch, %.1fs)"
                     % (epoch, bi, _n_bn, int(bn_imm["batches"]),
                        time.perf_counter() - _t_bn))
            except Exception as e:
                _log("BN", "ep%d step%d commit 后立即重估失败(%s: %s), 回落到 epoch 末"
                     % (epoch, bi, type(e).__name__, e))
        if use_prof:
            torch.cuda.synchronize()
            prof["opt"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        if runtime is not None:
            # 必须在 step 之后: 先让优化器走一步, 再拉回 ε-球内, 顺序反了就等于没约束
            stats.update(runtime.project_weights(progress))
        if use_prof:
            torch.cuda.synchronize()
            prof["proj"] += time.perf_counter() - t0
            t0 = time.perf_counter()
        if scheduler is not None:
            scheduler.step()
        # 注: lr 调度器是相对衰减(scheduler.step() 直接乘在 param_groups['lr'] 上),
        # 所以这里不能逐步乘系数(会指数塌成 1e-120), 干预只在 commit 事件上做一次。
        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += X.size(0)
        if use_prof:
            torch.cuda.synchronize()
            prof["proj"] += time.perf_counter() - t0
            t_last = time.perf_counter()
        if _tl_prof is not None:
            _tl_prof.step()

        # I5 有效秩(只读诊断): 每 every_steps 步算一次, 写 jsonl 并挂进本步统计。
        # 明确不改任何决策——它只回答"压缩到这一步, 权重还剩多少有效维度"。
        if _REFF_STATE.get("on") and bi % _REFF_STATE["every"] == 0:
            try:
                from only_train_once.utils.effective_rank import model_effective_rank
                pr, r90, nl = model_effective_rank(model, _REFF_STATE["p_star"])
                stats["r_eff"] = pr
                stats["r_eff_p"] = r90
                _REFF_STATE["last"] = (pr, r90)
                # 跌幅告警: 相对本次 run 的峰值掉超过 warn_drop 就喊一次(每期最多一次)。
                # 依据 11-22 A6: r_eff 从 35.67 一路掉到 1.40 才崩, 期间无任何信号。
                from only_train_once.utils.effective_rank import note_peak
                _note = note_peak(_REFF_STATE, pr, epoch, bi,
                                  _REFF_STATE.get("warn_drop", 0.3))
                if _note["warn"]:
                    _log("DISTILL",
                         "[REFF][WARN] r_eff 峰值 %.3f -> 当前 %.3f (跌 %.1f%%, 阈值 %.0f%%), "
                         "ep%d step%d; 权重已在塌缩, 这一步之后继续加压多半只掉分"
                         % (_note["peak"], pr, _note["ratio"] * 100.0,
                            _REFF_STATE.get("warn_drop", 0.3) * 100.0, epoch, bi))
                with open(_REFF_STATE["path"], "a", encoding="utf-8") as _fh:
                    _fh.write('{"epoch": %d, "step": %d, "r_eff": %.4f, '
                              '"r_eff_pstar": %.2f, "layers": %d, "p_star": %s}\n'
                              % (epoch, bi, pr, r90, nl, _REFF_STATE["p_star"]))
            except Exception as _e:
                _REFF_STATE["on"] = False
                _log("DISTILL", "[R_EFF] 计算失败, 已关闭探针: %r" % (_e,))

        if bi % 100 == 0:
            print(f"    Ep{epoch} [{bi}/{len(loader)}] loss={loss.item():.4f} "
                  f"acc={correct/total:.4f}", flush=True)
            if use_prof:
                # 分母必须是"本次打印覆盖的步数"(首个窗口 1 步, 之后 100 步)。
                # 旧实现用 max(bi,1): bi=200 时把 100 步的和除以 200, 数值被稀释成
                # 真实值的一半, bi=300 时三分之一 —— 越跑越小, 无法横向比较。
                n = bi + 1 if bi < 100 else 100
                print("    [PROF] ms/step " + " ".join(
                    f"{k}={v*1000/max(n,1):.1f}" for k, v in prof.items()), flush=True)
                for k in prof:
                    prof[k] = 0.0
            if stats and _DIST_LOG_ON:
                _log("DISTILL", f"ep{epoch} step{bi} " + " ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in stats.items()))

    if _tl_prof is not None:
        _tl_prof.stop()
        print("    [TIMELINE] 已导出 %s" % _tl_path, flush=True)
        try:
            tbl = _tl_prof.key_averages().table(sort_by="cuda_time_total", row_limit=14)
            for _line in tbl.splitlines():
                print("    [TIMELINE] " + _line, flush=True)
        except Exception as _e:
            print("    [TIMELINE] 汇总失败: %r" % (_e,), flush=True)

    if _GN_ACC:
        _gn_mean = sum(_GN_ACC) / len(_GN_ACC)
        _log("GRAD", "[DACO][GRAD] ep%d gnorm mean=%.3f max=%.3f n=%d%s" %
             (epoch, _gn_mean, max(_GN_ACC), len(_GN_ACC),
              (" clip=%.1f" % float(max_grad_norm)) if max_grad_norm > 0.0 else " no-clip"))
    return total_loss / total, correct / total


@torch.no_grad()
@torch.no_grad()
def reset_bn_stats(model, loader, device, batches=120):
    """用真实前向重估 BN running stats (官方 torch.optim.swa_utils.update_bn)。

    update_bn 内部就是 reset_running_stats -> momentum=None 累积平均 -> forward
    -> 复原原 momentum, 与旧的手写版本语义一致; 唯一差别是它没有 batch 上限,
    所以这里用 islice 限流, 并返回实际喂的 batch 数。
    训练中压缩(剪枝置零 + 量化)会让激活分布突变, 而 eval 用动量累积的旧统计,
    这是"压缩后 val 立刻崩、train acc 却仍很高"的直接原因。
    实测(feas_rcajs ep2): 原样 0.1306 -> 重估后 0.4602。
    """
    import itertools
    import torch.optim.swa_utils as _swa
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return 0
    avail = len(loader)
    k = int(batches) if batches and int(batches) > 0 else avail
    src = itertools.islice(loader, k)
    _swa.update_bn(src, model, device=device)
    return min(k, avail)


# ===== [FANIN] 存活通道补偿 =================================================
# 动机(待修②): 剪枝把输入通道打死后, conv 的有效 fan-in 变小, 同样 lr 下输出
# 的方差按 (1-f_in) 缩水 -> BN 归一化后的信号量整体变小; Adam 下的梯度缩放补偿
# 已被证否(V77 commit-lr −0.58pt), 所以走权重侧: 一次性把"仍有活的输入通道"的
# 权重列乘 1/sqrt(1-f_in), 把被剪掉的方差补回来。
# 为什么用"输入通道方差"而不是幅值/梯度: BN 的 bias 会让已剪通道的输出恒为常数,
# 幅值非零而方差严格为 0; 梯度同样会被常数偏置污染。方差是唯一能把"结构死亡"
# 和"良性常数偏置"分开的量。
# 约束: 只在 commit 事件后单次执行; 只动 kernel>=3 的主路径 conv(跳过 shortcut/
# downsample, 不动 BN); 不缩放已剪通道; 默认关闭, 关闭时每步只付一次 dict 判断。
_FANIN = {"on": False, "steps": 5, "max_scale": 2.0, "last_npr": 0,
          "active": False, "left": 0, "cnt": 0, "hooks": [], "mods": [], "var": [],
          "applied": {}}


def fanin_probe_begin(model):
    for _h in _FANIN["hooks"]:
        try:
            _h.remove()
        except Exception:
            pass
    _FANIN["hooks"] = []
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    _FANIN["mods"] = mods
    _FANIN["var"] = [torch.zeros(int(m.in_channels), device=m.weight.device,
                                 dtype=torch.float32) for _, m in mods]
    _FANIN["cnt"] = 0
    _FANIN["left"] = max(1, int(_FANIN["steps"]))

    def _mk(i):
        def _hk(mod, inp):
            if not _FANIN["active"] or not inp:
                return
            x = inp[0]
            if x is None or x.dim() != 4:
                return
            with torch.no_grad():
                _FANIN["var"][i] += x.detach().float().var(dim=(0, 2, 3), unbiased=False)
        return _hk

    for i, (_, m) in enumerate(mods):
        _FANIN["hooks"].append(m.register_forward_pre_hook(_mk(i)))
    _FANIN["active"] = True
    _log("FANIN", "commit 后开探针: %d 个 conv, 采 %d 步输入通道方差"
         % (len(mods), _FANIN["left"]))


def fanin_probe_finish(model):
    for _h in _FANIN["hooks"]:
        try:
            _h.remove()
        except Exception:
            pass
    _FANIN["hooks"] = []
    _FANIN["active"] = False
    n_c = max(1, int(_FANIN["cnt"]))
    rows = []
    with torch.no_grad():
        for (nm, m), v in zip(_FANIN["mods"], _FANIN["var"]):
            w = m.weight
            if w.dim() != 4 or int(w.shape[-1]) < 3:
                continue
            if ("shortcut" in nm) or ("downsample" in nm):
                continue
            vv = v / float(n_c)
            dead = vv <= 1e-8
            f_in = float(dead.float().mean().item())
            if f_in <= 1e-4:
                continue
            prev = float(_FANIN["applied"].get(nm, 0.0))
            if f_in <= prev + 1e-6:
                continue
            # 增量: 目标总量 1/sqrt(1-f_now), 已施加 1/sqrt(1-f_prev) -> 只补差额
            sc = min(float(_FANIN["max_scale"]),
                     math.sqrt(max(1.0 - prev, 1e-6) / max(1.0 - f_in, 1e-6)))
            w.data[:, ~dead] *= sc
            _FANIN["applied"][nm] = f_in
            rows.append("%s f_in=%.3f->%.3f s=%.3f" % (nm, prev, f_in, sc))
    _log("FANIN", "存活通道补偿: %d/%d conv 重标定%s"
         % (len(rows), len(_FANIN["mods"]),
            "" if not rows else " | " + "; ".join(rows[:6])))
    _FANIN["mods"] = []
    _FANIN["var"] = []
    _FANIN["cnt"] = 0
    _FANIN["left"] = 0
# ===== /[FANIN] =============================================================


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        loss = criterion(out, y)
        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


def collect_metrics(opt):
    group_sparsity, num_zero_groups = 0.0, 0
    avg_wb, min_wb = 0.0, 0
    avg_ab = 0.0
    num_pruned = 0
    total_groups = getattr(opt, "total_num_groups", 0)
    try:
        m = opt.compute_metrics()
        group_sparsity = m.group_sparsity
        num_zero_groups = m.num_zero_groups
    except Exception as e:
        print(f"  [WARN] compute_metrics: {e}")
    try:
        refresh_bit_layers(opt)
        wbits = [v.get("weight") for v in opt.bit_layers.values()
                 if v.get("weight") is not None]
        if wbits:
            avg_wb = sum(wbits) / len(wbits)
            min_wb = min(wbits)
        abits = [v.get("activation") for v in opt.bit_layers.values()
                 if v.get("activation") is not None]
        if abits:
            avg_ab = sum(abits) / len(abits)
    except Exception as e:
        print(f"  [WARN] bit_layers: {e}")
    try:
        num_pruned = len(getattr(opt, "pruned_group_idxes", []))
    except Exception:
        pass
    prune_ratio = num_pruned / max(total_groups, 1)
    bit_compress = 16.0 / max(avg_wb, 1e-6) if avg_wb > 0 else 1.0
    overall_compress = (1 - prune_ratio) * bit_compress
    # 论文口径的 BOPs 压缩率: CR = 32*32 / ((1-s) * w_bit * a_bit)
    # 注意与上面两个历史字段(16/avg_wb, 漏掉激活位宽)不是同一个口径, 仅供对照。
    # 修复(15:20): quant_mode=none 时 avg_wb/avg_ab 为 0, 旧分支把 CR_bops 直接写 0.0,
    # 于是纯剪枝实验的 DONE 行出现 "CR_old=1.4x CR_bops=0.0x" 这种假数据。
    # 未量化 = 32bit 保真, 按 32/32 参与口径即可, 不必给 0。
    _wb = avg_wb if avg_wb > 0 else 32.0
    _ab = avg_ab if avg_ab > 0 else 32.0
    cr_bops = (32.0 * 32.0) / ((1.0 - prune_ratio) * _wb * _ab)
    return dict(group_sparsity=group_sparsity, num_zero_groups=num_zero_groups,
                avg_wb=avg_wb, min_wb=min_wb, avg_ab=avg_ab,
                num_pruned=num_pruned,
                total_groups=total_groups, prune_ratio=prune_ratio,
                bit_compress=bit_compress, overall_compress=overall_compress,
                cr_bops=cr_bops)


# ===========================================================================
# 类别原型提取 (供 t-SNE 轨迹): 各类别特征均值
# ===========================================================================
@torch.no_grad()
def extract_class_prototypes(model, loader, device, feat_hook_target="avg_pool",
                             max_samples=2000, num_classes=10):
    """提取各类别的特征原型 (各类样本特征均值)。
    ResNet-20: hook avg_pool2d 输出 (B,64,1,1) -> (B,64)
    VGG-7:     hook classifier[0] 输出 (B,1024)
    max_samples: 限制样本数加速 (固定前 max_samples 个, 保证跨 epoch 一致)
    返回 prototypes (10, D), 每行是一个类别的特征均值。
    """
    model.eval()
    # 找目标模块
    target_mod = None
    if feat_hook_target == "avg_pool":
        for name, mod in model.named_modules():
            if name.endswith("avg_pool2d") and isinstance(mod, nn.AvgPool2d):
                target_mod = mod
                break
            if name.endswith("avg_pool") and isinstance(mod, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
                target_mod = mod
                break
    if target_mod is None:
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
                target_mod = mod
        if target_mod is None:
            clf = getattr(model, "classifier", None)
            if clf is None:
                for name, mod in model.named_modules():
                    if "classifier" in name and isinstance(mod, nn.Sequential):
                        clf = mod
                        break
            if clf is not None:
                target_mod = clf[0]
    if target_mod is None:
        raise RuntimeError("找不到特征提取目标模块")

    feats_container = {}
    def hook(m, i, o):
        feats_container["feat"] = o.detach()
    h = target_mod.register_forward_hook(hook)

    all_feats, all_labels = [], []
    n = 0
    for X, y in loader:
        X = X.to(device)
        _ = model(X)
        feat = feats_container["feat"]
        feat = feat.view(feat.size(0), -1).cpu().numpy()
        all_feats.append(feat)
        all_labels.append(y.numpy())
        n += feat.shape[0]
        if n >= max_samples:
            break
    h.remove()

    feats = np.concatenate(all_feats, axis=0)[:max_samples]
    labels = np.concatenate(all_labels, axis=0)[:max_samples]
    D = feats.shape[1]
    protos = np.zeros((num_classes, D), dtype=np.float32)
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:
            protos[c] = feats[mask].mean(axis=0)
    return protos


# ===========================================================================
# 单次实验
# ===========================================================================
def _flush_epoch_artifacts(args, mode, history, prototypes_seq):
    """每个 epoch 结束时增量落盘, 保证训练中断也能保留已产出的数据。

    产物:
      prototypes/{model}_{mode}_protos.npy  (T_sofar, 10, D) 类别原型序列
      {mode}_history.jsonl                  每行一个 epoch 的全部指标

    用覆盖写而非追加: 与内存中的 history 完全同步(幂等), 且文件很小
    (100 epoch 的 npy 约 256 KB, jsonl 约 20 KB), 写盘开销可忽略。
    """
    try:
        proto_dir = os.path.join(args.out, "prototypes")
        os.makedirs(proto_dir, exist_ok=True)
        if prototypes_seq:
            arr = np.stack(prototypes_seq, axis=0).astype(np.float32)
            np.save(os.path.join(proto_dir, f"{args.model}_{mode}_protos.npy"), arr)

        keys = list(history.keys())
        hp = os.path.join(args.out, f"{mode}_history.jsonl")
        with open(hp, "w", encoding="utf-8") as f:
            for i in range(len(history["epoch"])):
                f.write(json.dumps({k: history[k][i] for k in keys},
                                   ensure_ascii=False) + "\n")
    except Exception as e:  # 落盘失败不应打断训练
        print(f"  [WARN] 增量落盘失败: {e}", flush=True)


def _rcajs_state(rc):
    """把 RCAJS 控制器的可续训字段打平成 dict; 无控制器时返回 None。

    不存这些字段时, 续训后 current_sparsity 会停在 0, 于是
    delta_p = target - 0 恒为最大值, rate 直接顶到上限, 等于一期把预算花完。
    """
    if rc is None:
        return None
    import math
    _pk = getattr(rc, "prev_kl_div", None)
    _pk_out = None
    if isinstance(_pk, (int, float)):
        _pk_out = float(_pk) if math.isfinite(float(_pk)) else None
    return {
        "current_sparsity": float(getattr(rc, "current_sparsity", 0.0) or 0.0),
        "curr_pruning_rate": float(getattr(rc, "curr_pruning_rate", 0.0) or 0.0),
        "early_stopped": bool(getattr(rc, "early_stopped", False)),
        "prev_kl_div": _pk_out,
        "kl_history": [float(x) for x in (getattr(rc, "kl_history", None) or [])
                       if isinstance(x, (int, float))],
        "bit_layers_below_max_count": int(getattr(rc, "bit_layers_below_max_count", 0) or 0),
        "bit_layers_total_count": int(getattr(rc, "bit_layers_total_count", 0) or 0),
        "bit_reduction_triggered": bool(getattr(rc, "bit_reduction_triggered", False)),
    }


def _rng_state():
    """收集可恢复的 RNG 状态(torch / cuda / numpy / python)。

    为什么必须存: 续训/fork 若不恢复 RNG, 数据顺序与教师随机取样都会变, "同一 ckpt + 同一
    配置"两条臂就不再等价。11-21 实测: 从 probe_mgd_norm_energy ep27 分叉续跑, 教师集从
    原跑的 [50,28,26]/[50,29,10] 变成 [50,28]/[50,29,28], val 由 0.1181 变成 0.8424 ——
    也就是说 divergence 之类的边界事件无法归因到配置, 只能归因到数据顺序。
    """
    st = {"torch": torch.get_rng_state()}
    try:
        if torch.cuda.is_available():
            st["cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        pass
    try:
        import numpy as _np
        st["numpy"] = _np.random.get_state()
    except Exception:
        pass
    try:
        import random as _rd
        st["python"] = _rd.getstate()
    except Exception:
        pass
    return st


def _restore_rng(st):
    """_rng_state 的逆操作; 任一段失败只影响可复现性, 不应让续训直接中断。"""
    ok = []
    # 注意 torch.load(map_location=device) 会把这两段 ByteTensor 搬到 GPU 上, 而
    # set_rng_state/set_rng_state_all 只接受 CPU 张量, 必须先 .cpu()。
    # 11-21 实测漏了这步: 日志只打出 "已恢复 numpy/python", torch/cuda 两段被静默跳过,
    # 于是 rngB 的 ep52 val 0.8867 与 rngA 的 0.8842 对不上(数据顺序仍然错开)。
    try:
        if st.get("torch") is not None:
            torch.set_rng_state(st["torch"].cpu().to(torch.uint8))
            ok.append("torch")
    except Exception as _e:
        print("  [RESUME][WARN] torch rng 恢复失败: %s" % _e, flush=True)
    try:
        if st.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in st["cuda"]])
            ok.append("cuda")
    except Exception as _e:
        print("  [RESUME][WARN] cuda rng 恢复失败: %s" % _e, flush=True)
    try:
        if st.get("numpy") is not None:
            import numpy as _np
            _np.random.set_state(st["numpy"])
            ok.append("numpy")
    except Exception:
        pass
    try:
        if st.get("python") is not None:
            import random as _rd
            _rd.setstate(st["python"])
            ok.append("python")
    except Exception:
        pass
    return ok


def _save_ckpt(path, model, opt, scheduler, epoch, history, prototypes_seq,
               total_epochs=None, full_proto=True):
    """保存可续训的完整状态。

    注意 GETA 的一阶/二阶动量缓冲是优化器的自定义属性(first_moment_grads /
    second_moment_grads), 不在 torch.optim 的标准 state 里, 必须单独存,
    否则续训后 Adam 的 v 需要重新估计, 会造成 loss 突跳。
    history 与 prototypes 一并保存, 保证续训后 t-SNE 轨迹不断档。
    """
    torch.save({
        "epoch": epoch,                      # 已完成的 epoch 数(1-based)
        "total_epochs": total_epochs,
        "model": model.state_dict(),
        "scheduler": scheduler.state_dict(),
        "opt_moments": {
            "first": getattr(opt, "first_moment_grads", {}),
            "second": getattr(opt, "second_moment_grads", {}),
        },
        "num_steps": getattr(opt, "num_steps", 0),
        # 剪枝账本: 期号/位宽表/已剪组。不存的话续训时 curr_pruning_period 从 0 重数,
        # cosine 头部预算(约 9 组)会在第一个 period 一次性放出来, spars 直接跳 2 个点。
        # max_bit_wt 也必须存: 它是"逐次降档"后的当前上限, 缺了会重置成 16,
        # 于是 phi_b = below_max/total = 1.0 > 0.9, 续训第一期就误触发一次降档(实测 bauto 中招)。
        "opt_prune": {
            "curr_pruning_period": getattr(opt, "curr_pruning_period", 0),
            "bit_layers": dict(getattr(opt, "bit_layers", {}) or {}),
            "pruned_group_idxes": list(getattr(opt, "pruned_group_idxes", []) or []),
            "max_bit_wt": getattr(opt, "max_bit_wt", None),
            "bit_layers_below_max_count": getattr(opt, "bit_layers_below_max_count", 0),
            "bit_layers_total_count": getattr(opt, "bit_layers_total_count", 0),
            "bit_reduction_triggered": getattr(opt, "bit_reduction_triggered", False),
        },
        # RCAJS 控制器状态。剪枝账本只记"剪了哪些组", 不记控制器眼里的当前稀疏度;
        # 缺这段续训后 sparsity=0, delta_p 满格, rate 顶到上限。
        "opt_rcajs": _rcajs_state(getattr(opt, "rcajs", None)),
        # 数据顺序/教师取样都吃 RNG; 不存这段, fork 与连续跑就不等价(见 _rng_state 注释)。
        "rng": _rng_state(),
        "history": history,
        # 原型序列只进 latest: 每 epoch 一份 (1000,512) fp32=2.05MB, 写进每个 ep
        # 快照会让 ckpt 随期数线性增长(ep30 单份 ~168MB, 30 份多占 ~0.9GB)。
        "prototypes": (list(prototypes_seq) if full_proto else []),
    }, path)


def _resume_from(path, model, opt, scheduler, history, prototypes_seq, device,
                 total_epochs=None):
    """从 ckpt 恢复现场, 返回已完成的 epoch 数。"""
    try:
        ck = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # 老版本 torch 无 weights_only 参数
        ck = torch.load(path, map_location=device)

    saved_total = ck.get("total_epochs")
    if (saved_total is not None and total_epochs is not None
            and saved_total != total_epochs):
        print(f"  [RESUME][WARN] ckpt total_epochs={saved_total} 与本次 "
              f"{total_epochs} 不一致, 余弦退火曲线的 T_max 变化会导致学习率"
              f"不连续; 续训请使用完全相同的 --warmup-epochs/--epochs",
              flush=True)

    model.load_state_dict(ck["model"])

    # RNG 恢复: 必须在 dataloader 第一次取 batch 之前(此处满足), 否则数据顺序已经错开。
    _rng = ck.get("rng")
    if _rng:
        _ok = _restore_rng(_rng)
        print("  [RESUME] rng: 已恢复 %s (数据顺序/教师取样与连续跑一致)"
              % "/".join(_ok) if _ok else "  [RESUME][WARN] rng 恢复失败", flush=True)
    else:
        print("  [RESUME][WARN] ckpt 无 rng 段: 数据顺序与教师取样从当前种子重来, "
              "本臂与连续跑不可逐期对比", flush=True)

    mom = ck.get("opt_moments") or {}
    # 只恢复参数名能对上的动量 buffer。旧版 ckpt 用的是 (group_idx, param_idx)
    # 索引 key, 剪枝重排 param_groups 后必然错位, 直接丢弃比套错更安全。
    valid_names = {n for g in opt.param_groups for n in g["p_names"]}
    for attr, key in (("first_moment_grads", "first"),
                      ("second_moment_grads", "second")):
        saved = mom.get(key) or {}
        restored = {k: v for k, v in saved.items() if k in valid_names}
        setattr(opt, attr, restored)
        dropped = len(saved) - len(restored)
        if dropped:
            print(f"  [RESUME] {attr}: 丢弃 {dropped} 个无法匹配的旧 buffer "
                  f"(动量将从 0 重新估计)", flush=True)
    opt.num_steps = ck.get("num_steps", opt.num_steps)

    # 剪枝账本恢复(对应 _save_ckpt 里的 opt_prune)。老 ckpt 没有这段时,
    # 按已完成 epoch 推期号(本仓库一期一 epoch), 位宽表从模型的 d_quant/q_m_wt 反读;
    # 否则 curr_pruning_period 从 0 重数, cosine 头部预算会在第一个 period 集中放出来。
    _op = ck.get("opt_prune") or {}
    if _op:
        opt.curr_pruning_period = int(_op.get("curr_pruning_period", 0))
        opt.bit_layers = dict(_op.get("bit_layers") or {})
        opt.pruned_group_idxes = list(_op.get("pruned_group_idxes") or [])
        if _op.get("max_bit_wt") is not None:
            opt.max_bit_wt = int(_op["max_bit_wt"])
        opt.bit_layers_below_max_count = int(_op.get("bit_layers_below_max_count", 0))
        opt.bit_layers_total_count = int(_op.get("bit_layers_total_count", 0))
        opt.bit_reduction_triggered = bool(_op.get("bit_reduction_triggered", False))
        print(f"  [RESUME] 剪枝账本: period={opt.curr_pruning_period} "
              f"bit_layers={len(opt.bit_layers)} pruned={len(opt.pruned_group_idxes)} "
              f"max_bit_wt={opt.max_bit_wt}", flush=True)
        # 【Bug Fix 11-25】resume 只恢复了全局账本, 逐组 pruned_idxes 为空 ->
        # 每步 fix_pruned_groups_as_zeros 对"续跑前已剪"的组失效, 已剪通道随训练
        # 漂回非零(实测 fork 臂 6 期 实测稀疏 0.1696->0.0424, 连续跑恒差 0.0067)。
        try:
            _n_restored = 0
            if hasattr(opt, "restore_pruned_idxes_from_global"):
                _n_restored = opt.restore_pruned_idxes_from_global(list(opt.pruned_group_idxes))
            print(f"  [RESUME] 逐组剪枝账本重建: {_n_restored} 个通道重新进入 pruned_idxes "
                  f"(全局账本 {len(opt.pruned_group_idxes)} 组, 已就地置零)", flush=True)
        except Exception as _e:
            print(f"  [RESUME][WARN] 逐组剪枝账本重建失败({_e}): 已剪通道可能漂回非零", flush=True)
    else:
        _done = int(ck.get("epoch", 0))
        _periods = getattr(opt, "pruning_periods", 0) or _done
        opt.curr_pruning_period = min(_done, _periods)
        try:
            _bits = {}
            for _g in opt.param_groups:
                if _g.get("is_prunable", True):
                    _bits.update(opt.get_bitwidth_dict(_g))
            opt.bit_layers = _bits
            # max_bit_wt 是"逐次降档后的当前上限", 老 ckpt 只能从位宽表反推:
            # 取实测最大位宽, 否则重置成 16 会让 phi_b=1.0 > 0.9 伪触发一次降档。
            _wbits = [v.get("weight") for v in _bits.values()
                      if isinstance(v, dict) and v.get("weight") is not None]
            if _wbits:
                opt.max_bit_wt = int(max(_wbits))
            print(f"  [RESUME] 老 ckpt 无剪枝账本: 期号按 epoch 推为 "
                  f"{opt.curr_pruning_period}, 位宽表反读 {len(_bits)} 层, "
                  f"max_bit_wt 反推为 {getattr(opt, 'max_bit_wt', None)}", flush=True)
        except Exception as _e:
            print(f"  [RESUME][WARN] 位宽表反读失败({_e}), 保持为空", flush=True)

    # RCAJS 控制器状态恢复: 没有这段时用"已剪组数/总组数"反推,
    # 这是最可信的兜底(实测续跑日志 sparsity=0.0000 而实际已 0.2946)。
    _rc = getattr(opt, "rcajs", None)
    _rs = ck.get("opt_rcajs") or {}
    if _rc is not None:
        _rc.total_groups = int(getattr(_rc, "total_groups", 0) or 0)
        _sp = _rs.get("current_sparsity", None)
        if _sp is None or float(_sp) <= 0.0:
            _pruned_n = len(getattr(opt, "pruned_group_idxes", []) or [])
            _sp = _pruned_n / max(int(getattr(_rc, "total_groups", 1) or 1), 1)
        _rc.current_sparsity = float(_sp)
        if _rs.get("curr_pruning_rate") is not None:
            _rc.curr_pruning_rate = float(_rs["curr_pruning_rate"])
        _rc.early_stopped = bool(_rs.get("early_stopped", False))
        _pk = _rs.get("prev_kl_div", None)
        _rc.prev_kl_div = float(_pk) if _pk is not None else None
        _klw = int(getattr(_rc, "kl_window_size", 5) or 5)
        _rc.kl_history = [float(x) for x in (_rs.get("kl_history") or [])][-_klw:]
        if _rs.get("bit_layers_below_max_count") is not None:
            _rc.bit_layers_below_max_count = int(_rs["bit_layers_below_max_count"])
        if _rs.get("bit_layers_total_count") is not None:
            _rc.bit_layers_total_count = int(_rs["bit_layers_total_count"])
        if _rs.get("bit_reduction_triggered") is not None:
            _rc.bit_reduction_triggered = bool(_rs["bit_reduction_triggered"])
        print(f"  [RESUME] RCAJS: sparsity={_rc.current_sparsity:.4f} "
              f"rate={_rc.curr_pruning_rate:.4f} early_stopped={_rc.early_stopped} "
              f"kl_hist={len(_rc.kl_history)}"
              f"{'' if _rs else ' (ckpt 无 opt_rcajs, 稀疏度按已剪组数反推)'}",
              flush=True)

    # 恢复调度器时只 load_state_dict 是不够的: torch 2.x 的 CosineAnnealingLR
    # 在 step() 里用"相对上一步的衰减比"乘在 param_groups['lr'] 上, 而
    # load_state_dict 只还原 last_epoch/_last_lr, 不回写 lr 到 param_groups。
    # 于是续训第一步仍从 base_lr(0.1) 出发, 比例对但起点错 ——
    # 实测从 ep50(lr 6.70e-03) 续进 cooldown, ep51 打出 8.14e-02(15 倍),
    # 十期走完 0.0814/0.0645/.../0 这条假曲线, cooldown 等于被重置成"高 lr 短余弦"。
    # 必须把 _last_lr 显式写回每个 param_group, 起点才接得连续跑的轨迹。
    try:
        scheduler.load_state_dict(ck["scheduler"])
        _last_lr = list(ck["scheduler"].get("_last_lr") or [])
        if _last_lr:
            for _g, _lr in zip(opt.param_groups, _last_lr):
                _g["lr"] = float(_lr)
            print("  [RESUME] scheduler: last_epoch=%s T_max=%s lr 写回 %.3e" % (
                scheduler.last_epoch, getattr(scheduler, "T_max", None),
                opt.param_groups[0]["lr"]), flush=True)
    except Exception as e:
        print(f"  [RESUME][WARN] scheduler 恢复失败({e}), 从当前 step 重新计时")

    saved_hist = ck.get("history", {})
    for k in history:
        history[k] = list(saved_hist.get(k, []))
    prototypes_seq.clear()
    prototypes_seq.extend([np.asarray(p) for p in ck.get("prototypes", [])])

    return int(ck.get("epoch", 0))


def run_experiment(args, mode):
    global DISTILL_RUNTIME
    set_seed(args.seed, args.deterministic,
             getattr(args, "cudnn_benchmark", False))
    if getattr(args, "no_tf32", False):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        print("[PRECISION] TF32 已禁用: cudnn conv / matmul 走 fp32 累加", flush=True)
    # 模型/数据集规格: arch 查表 + CLI 覆盖, 归一化统计跟着 dataset 走
    spec = model_spec(args.model, getattr(args, "num_classes", 0),
                      getattr(args, "img_size", 0))
    args.num_classes = spec["num_classes"]
    args.img_size = spec["img_size"]
    if getattr(args, "norm_mean", None) is None:
        args.norm_mean = list(NORM_PRESETS[spec["norm"]]["mean"])
    if getattr(args, "norm_std", None) is None:
        args.norm_std = list(NORM_PRESETS[spec["norm"]]["std"])
    _dev_pref = str(getattr(args, "device", "auto") or "auto").lower()
    if _dev_pref == "cpu":
        device = torch.device("cpu")
    elif _dev_pref == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print(f"  Experiment: {mode.upper()}  (model={args.model}, "
          f"warmup={args.warmup_epochs}, joint={args.epochs})")
    print(f"  Data: {args.dataset} img={args.img_size} cls={args.num_classes}")
    print(f"  Device: {device}")
    print(f"{'='*70}")

    trainloader, testloader = get_dataloaders(
        _resolve_data_dir(args.data_dir), args.batch_size, args.num_workers,
        seed=args.seed, random_data=args.random_data,
        fast=not getattr(args, "legacy_data", False),
        norm_mean=args.norm_mean, norm_std=args.norm_std,
        crop_padding=args.crop_padding, hflip=args.hflip,
        eval_batch_size=args.eval_batch_size,
        dataset=getattr(args, "dataset", "cifar10"), img_size=args.img_size,
        train_subset=getattr(args, "train_subset", 0),
        eval_subset=getattr(args, "eval_subset", 0))
    steps_per_epoch = len(trainloader)
    _log("DATA", f"train batches={steps_per_epoch} test batches={len(testloader)}")

    # BN 重估专用 loader: 无增强(不做 crop/flip), 否则统计被增强噪声摊宽
    # (abl_bn3 实测: 用带增强 trainloader 重估, ep3 从 0.6969 掉到 0.5164)
    bn_loader = None
    if not args.random_data and not getattr(args, "legacy_data", False):
        if getattr(args, "dataset", "cifar10") == "imagenet":
            import torchvision.transforms as T
            from torchvision.datasets import ImageFolder
            _bn_set = ImageFolder(
                os.path.join(_resolve_data_dir(args.data_dir), "train"),
                transform=T.Compose([
                    T.Resize(int(round(args.img_size * 256.0 / 224.0))),
                    T.CenterCrop(args.img_size),
                    T.ToTensor(),
                    T.Normalize(tuple(args.norm_mean), tuple(args.norm_std))]))
            _bn_set = _stratified_subset(_bn_set, getattr(args, "bn_subset", 2000))
        else:
            _bn_set = _FastCIFARLocal(_resolve_data_dir(args.data_dir), train=True,
                                      augment=False, mean=args.norm_mean,
                                      std=args.norm_std)
        # 16:22: batch size 可配。原来写死 256, CIFAR 50000 张只够 196 batch,
        # 而 bn_recalib_batches 默认 300 -> 想要的重估量永远拿不到(静默截断)。
        _bn_bs = max(1, int(getattr(args, "bn_recalib_bs", 128)))
        bn_loader = torch.utils.data.DataLoader(
            _bn_set, batch_size=_bn_bs, shuffle=False,
            num_workers=0, pin_memory=True)
        _log("BN", f"BN 重估 loader: {len(_bn_set)} 张无增强训练图")
        _bn_batches = len(bn_loader)
        _req = int(getattr(args, "bn_recalib_batches", 300))
        _log("BN", f"BN 重估能力: {len(_bn_set)} 张 / {_bn_batches} batch"
                    f"(bs={_bn_bs}), bn_recalib_batches={_req}"
                    + ("" if _bn_batches >= _req
                       else f" -> 实际只会用到 {_bn_batches} batch"
                            f"(上限 {len(_bn_set)} 张 = {_req * _bn_bs} 张需求的"
                            f" {len(_bn_set) / max(_req * _bn_bs, 1):.0%}); "
                            f"调小 --bn-recalib-bs 或换更大数据子集"))
        args._bn_batches_avail = _bn_batches

    # 热身阶段不量化: 全精度模型先练到高精度, 进 joint 再转成量化模型并重建优化器。
    # 之前是一开始就 model_to_quantize_model, 于是位宽参数在热身期被一起训,
    # 实测 100 epoch 从 8.23 漂到 4.55 bit —— 等于拿 4-bit 模型从零学, 精度天花板很低。
    # 先归一化再判, 避免 none 被当成"非 weight_only"塞进 W+A 分支。
    args.quant_mode = normalize_quant_mode(getattr(args, "quant_mode", None))
    want_quant = args.quant_mode != "none"
    if not want_quant:
        _fb = PAPER_DEFAULTS.get("fixed_bit_wt")
        _br = PAPER_DEFAULTS.get("bit_reduction")
        if (_fb not in (None, 0)) or (int(_br or 0) != 0):
            _log("QUANT", f"quant_mode=none: 位宽配置全部忽略(fixed_bit_wt={_fb}, "
                          f"bit_reduction={_br}); 模型里不存在量化层, 位宽无从谈起")
    warmup = 0 if args.quick_test else args.warmup_epochs
    # 起点是"热身阶段产出的全精度权重"时, 也要走 defer: 先把 FP32 权重灌进全精度模型,
    # 进 joint 那一刻再转量化。否则 FP32 权重里的 q_m_wt/d_quant 全是初始化值,
    # 等于用一个位宽乱定的量化模型接手高精度起点(还缺少跨层量化统计)。
    init_path_peek = getattr(args, "init_from", None)
    init_is_fp32 = False
    if init_path_peek and os.path.exists(init_path_peek):
        try:
            _sd = torch.load(init_path_peek, map_location="cpu", weights_only=False)
            for _k in ("model", "model_state_dict", "state_dict"):
                if isinstance(_sd, dict) and isinstance(_sd.get(_k), dict):
                    _sd = _sd[_k]
                    break
            init_is_fp32 = not any("d_quant" in str(k) for k in _sd.keys())
        except Exception:                        # 读不动就让下面的加载逻辑报错
            init_is_fp32 = False
    # 续训自"量化阶段"的快照时必须按量化模型构造:
    # ckpt 里有 66 个 d_quant/q_m_*/t_quant_* 键, FP32 壳子 load_state_dict(strict=True)
    # 直接崩; 就算放宽 strict, 优化器也是按 FP32 参数建的, 量化参数拿不到更新。
    resume_ckpt_quant = False
    if getattr(args, "resume_from", None) or getattr(args, "resume", False):
        _rp = (getattr(args, "resume_from", None)
               or os.path.join(args.out, "checkpoints",
                               f"{args.model}_{mode}_latest.pt"))
        if os.path.exists(_rp):
            try:
                _sd = torch.load(_rp, map_location="cpu", weights_only=False)
                for _k in ("model", "model_state_dict", "state_dict"):
                    if isinstance(_sd, dict) and isinstance(_sd.get(_k), dict):
                        _sd = _sd[_k]
                        break
                resume_ckpt_quant = any("d_quant" in str(k) for k in _sd.keys())
            except Exception:                    # 读不动交给 _resume_from 报错
                resume_ckpt_quant = False
    defer_quant = want_quant and (warmup > 0 or init_is_fp32) and not resume_ckpt_quant
    model, dummy = build_model(args.model, device, quant_mode=args.quant_mode,
                               quantize=(want_quant and not defer_quant),
                               num_classes=args.num_classes,
                               img_size=args.img_size)
    if want_quant and not defer_quant:
        _apply_act_bypass(model, PAPER_DEFAULTS.get("act_bypass_layers"))
    if want_quant and not defer_quant and args.quant_mode != "weight_only":
        _calibrate_act_quant(model, trainloader,
                             batches=getattr(args, "quant_calib_batches", 8),
                             ratio=PAPER_DEFAULTS.get("act_clip_ratio", 1.0),
                             ratio_map=PAPER_DEFAULTS.get("act_clip_ratio_map"))
    log_dir = os.path.join(args.out, "logs", mode)
    oto, opt = build_optimizer(model, dummy, device, mode, args.epochs, log_dir,
                               variant=args.variant, lr=args.lr, first_momentum=args.momentum,
                               lr_quant=args.lr_quant,
                               weight_decay=args.weight_decay,
                               importance_criteria=args.importance_criteria,
                               projection_periods=args.projection_periods,
                               projection_steps=args.projection_steps,
                               pruning_steps=args.pruning_steps)
    if defer_quant:
        if warmup > 0:
            _log("QUANT", f"热身 {warmup} epoch 用全精度模型; 进入 joint 时再转量化"
                          f"({args.quant_mode}) 并按 joint 段重建优化器/调度器")
        else:
            _log("QUANT", f"起点是全精度权重({os.path.basename(init_path_peek)}): 先按 FP32 加载, "
                          f"joint 第 1 步前再转量化({args.quant_mode}) 并按 joint 段重建优化器/调度器")
    elif not want_quant:
        _log("QUANT", "quant_mode=none: 全程不量化(纯 FP32 模型), joint 段只做结构剪枝; "
                      "d_quant/q_m/t_quant 一个都不建, DONE 行 w_bit 应为 0")

    joint = args.epochs
    # cooldown: 剪枝与位宽下降全部结束后, 固定的压缩结构上只做 finetune。
    # 与 run_daco_cifar10 的 warmup/joint/cooldown 三段调度保持一致。
    cooldown = 0 if args.quick_test else getattr(args, "cooldown_epochs", 0)
    total = warmup + joint + cooldown
    # baseline 必须是纯 GETA: 固定预算 + 不调用 RCAJS, 否则 exp(-βΔ)/Ψ 仍会
    # 改变剪枝节奏, 两边稀疏度就不再逐期一致。
    # DACO 的调度差异体现在预算数组的"形状"上(余弦 前多后少), 而不是让 rcaJS
    # 用绝对速率覆盖数组 —— r_p 是 0.08→0.01 的绝对速率, ceil(0.08*448)=36 组/期,
    # 224/36 ≈ 6.2, 会在第 7 个 epoch 就剪满 0.5, 形状完全失效。
    budget = "fixed" if mode == "baseline" else getattr(args, "prune_budget", "fixed")
    # 形状: baseline 阶梯均摊, DACO 余弦前多后少; 两边总和都严格等于 target(0.5)
    shape = "linear" if mode == "baseline" else getattr(args, "prune_shape", "cosine")
    configure_training_schedule(opt, warmup, joint, steps_per_epoch,
                                prune_shape=shape,
                                prune_floor=getattr(args, "prune_floor", 0.0),
                                prune_budget=budget,
                                prune_end_ratio=getattr(args, "prune_end_ratio", 1.0),
                                prune_layer_cap=getattr(args, "prune_layer_cap", 0.0),
                                prune_size_bias=getattr(args, "prune_size_bias", 0.0),
                                tag=mode)

    # 余弦退火: eta_min 必须显著小于起始 lr, 否则退火失效。
    # 原先写死 1e-3, 在 sgd/lr=0.1 时是 0.1->0.001 的正常衰减; 但改成
    # adam/lr=1e-3 后起点与终点都是 1e-3, 等于全程恒定学习率,
    # 会显著压低最终精度并放大剪枝阶段的准确率震荡。
    eta_min = args.lr * args.lr_eta_min_ratio
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total * steps_per_epoch, eta_min=eta_min)
    _log("SCHED", f"{mode} CosineAnnealingLR lr {args.lr:g} -> {eta_min:g} "
                  f"over {total * steps_per_epoch} steps")
    criterion = nn.CrossEntropyLoss()

    # 每 epoch 记录: 指标 + 类别原型
    history = {"epoch": [], "phase": [], "train_acc": [], "val_acc": [],
               "train_loss": [], "val_loss": [],
               "prune_ratio": [], "avg_weight_bit": [], "group_sparsity": [],
               "avg_act_bit": [], "cr_bops": [],
               "bit_compress": [], "overall_compress": [], "lr": []}
    prototypes_seq = []  # list of (10, D) arrays, 每 epoch 一个

    cfg = BASELINE_OVERRIDE if mode == "baseline" else PAPER_DEFAULTS
    feat_target = "avg_pool" if args.model == "resnet20" else "classifier"

    # ---- 断点续训 ----
    ckpt_dir = os.path.join(args.out, "checkpoints")
    # 覆盖保护: 同一个 out 目录里已经有 epoch 快照时不静默覆盖。
    # 两个实验写同一个 out 会互相踩 ckpt 与 history.jsonl, 事后极难分辨。
    if os.path.isdir(ckpt_dir):
        # 认该 mode 下任意 .pt（含 _latest/_final）：ckpt_every=0 的臂只落这两个，
        # 只查 *_ep*.pt 会让"重跑同 out"静默覆盖掉唯一的 final 快照。
        _pfx = f"{args.model}_{mode}"
        existing = [f for f in os.listdir(ckpt_dir)
                    if f.startswith(_pfx) and f.endswith(".pt")]
        do_resume = bool(getattr(args, "resume_from", None)
                         or getattr(args, "resume", False))
        if existing and not do_resume and not getattr(args, "overwrite", False):
            raise SystemExit(
                f"[CONFIG] out={args.out} 的 checkpoints/ 里已有 {len(existing)} 个 "
                f"{_pfx}*.pt (最新 {sorted(existing)[-1]})。\n"
                f"  换一个 out, 或显式 --overwrite / --resume / --resume-from 后再跑。")
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_ckpt = os.path.join(ckpt_dir, f"{args.model}_{mode}_latest.pt")
    start_ep = 0
    # --resume-from 优先: 允许从任意快照(例如 warmup 结束的 ep15)续训,
    # 而不是只能从 latest 恢复 —— 改代码后想复用已完成的前段时必须这个。
    resume_path = getattr(args, "resume_from", None)
    if resume_path and not os.path.exists(resume_path):
        _log("RESUME", f"{mode} 指定的 {resume_path} 不存在, 从头开始")
        resume_path = None
    if resume_path is None and getattr(args, "resume", False):
        resume_path = latest_ckpt if os.path.exists(latest_ckpt) else None
        if resume_path is None:
            _log("RESUME", f"{mode} 未找到 {latest_ckpt}, 从头开始")
    if resume_path:
        start_ep = _resume_from(resume_path, model, opt, scheduler,
                                history, prototypes_seq, device, total)
        _log("RESUME", f"{mode} 从 {resume_path} 恢复, 已完成 {start_ep} epoch, "
                       f"num_steps={opt.num_steps}")

        # 原型抽取关闭时不要带上 ckpt 里的旧序列: 实测 latest 169.6MB 而同期 ep28 单份
        # 只有 93.6MB, 差的 76MB 全是前面 epoch 积下的陈旧原型, 续训还会继续背着走。
        if args.prototypes_max_samples <= 0:
            prototypes_seq.clear()

    # ---- 续训换 lr(P2 分叉用) ----
    # 为什么必须单独开一个口子: 上面 _resume_from 会把 ckpt 里的 _last_lr 写回
    # param_groups, 于是"改 yaml 的 lr 再 --resume-from"完全不生效 —— 老余弦
    # 会把旧 lr 原样带回来。这里在恢复之后重建一条新余弦:
    # 起点 = lr_override_on_resume, 在"剩余期数"内退到 eta_min。
    # 用途: 同一个 ckpt(压缩进度相同)分别用 lr、lr/2、lr/4 走完剩余期,
    # 看"到了这个压缩进度该用多大 lr", 而不是靠重跑整条轨迹猜。
    _lr_ovr = getattr(args, "lr_override_on_resume", None)
    if _lr_ovr and resume_path:
        _lr0 = float(_lr_ovr)
        for _g in opt.param_groups:
            _g["lr"] = _lr0
        _remain = max(1, (total - start_ep) * steps_per_epoch)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=_remain, eta_min=_lr0 * args.lr_eta_min_ratio)
        _log("SCHED", f"{mode} [LR-OVERRIDE] 续训起点 lr {_lr0:g} -> "
                      f"{_lr0 * args.lr_eta_min_ratio:g}, 剩余 "
                      f"{total - start_ep} 期 / {_remain} step 退火")

    # 只灌权重、不当续训: 用于"拿热身完的权重当起点, 从 ep0 重开 15 期压缩调度"。
    # 与 --resume-from 的区别: 后者保留 epoch 计数/优化器/调度器状态, 是真正的接续;
    # 前者是"新的实验, 旧权重", 压缩期号从第 1 期开始。
    init_path = getattr(args, "init_from", None)
    # 续训时绝不能再灌 init_from: 它在 _resume_from 之后执行, 会把续训那个 epoch 的
    # 量化权重整个盖回"压缩前的高精度起点"。踩过: 续训后 ep24 step0 loss=14.58。
    if init_path and resume_path:
        _log("INIT", f"{mode} 续训模式, 跳过 init_from({os.path.basename(init_path)}), "
                     f"权重来自续训快照")
        init_path = None
    if init_path:
        if not os.path.exists(init_path):
            raise SystemExit(f"[INIT] --init-from 指定的 {init_path} 不存在")
        sd = torch.load(init_path, map_location=device, weights_only=False)
        if isinstance(sd, dict):
            for k in ("model", "model_state_dict", "state_dict"):
                if isinstance(sd.get(k), dict):
                    sd = sd[k]
                    break
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # 量化派生量(d_quant/q_m_*/t_quant_*/scale)不参与"权重是否对得上"的判断:
        # 它们在量化层里由 bit 宽度重新初始化, 真正的权重是 conv/bn/fc 那些。
        fatal = [k for k in missing
                 if not any(t in k for t in ("quant", "q_m", "d_quant", "t_quant", "scale"))]
        if fatal:
            raise SystemExit(f"[INIT] {init_path} 权重对不上, 缺关键参数: {fatal[:6]}")
        _log("INIT", f"{mode} 只用 {init_path} 的权重起步(epoch 从 0 重数, "
                     f"调度器/优化器全新; 非续训)")

    # 均衡必须在权重加载之后、转量化之前: 它改的是 conv/bn 的数值, 量化层的 q_m
    # 初始化要读均衡后的 max|w|。
    _eq = float(PAPER_DEFAULTS.get("weight_equalize") or 0.0)
    if want_quant and _eq > 0:
        _equalize_channels(model, _eq)

    # 续训起点已经越过本次总 epoch 时, 循环会一次都不跑, 静默存个 final 就退出。
    # 这个坑真的踩过(distill_from100 10 秒 rc=0, spars=0): 必须在这里拦。
    if start_ep >= total:
        raise SystemExit(
            f"[RESUME] 起点 ep{start_ep} >= 本次总 epoch {total}, 训练循环会空转。"
            f" 想'从该权重起跑新一段压缩+蒸馏'请改用 --init-from {resume_path};"
            f" 想真正接着跑请把 epochs 设成 > {start_ep}。")

    t0 = time.time()

    # 只读剪枝诊断探针: 逐 epoch 记录中间输出/权重/量化权重/BN 的变化。
    # 不参与反传, 失败只打日志; 目前只给 F5 这类"看剪枝过程"的实验开。
    _PROBE = None
    _probe_cfg = ((DISTILL_CFG or {}).get("diagnostics") or {}).get("probe") or {}
    if _probe_cfg.get("enabled"):
        from only_train_once.diagnostics.prune_probe import PruneProbe
        _PROBE = PruneProbe(_probe_cfg, device, args.out, log=_log)
        _log("DIAG", f"prune probe 开启: every={_PROBE.every} epoch, "
                     f"layers={_PROBE.layers}, path={_PROBE.path}")

    runtime = None
    runtime_ready = False
    for ep in range(start_ep, total):
        # 每期起始按 MSE 解析重校准权重步长（qm_refit 关闭时为空操作）
        _qm_refit_step(model, ep, mode)
        phase = ("warmup" if ep < warmup
                 else "joint" if ep < warmup + joint
                 else "cooldown")

        # 热身 -> joint 的交界: 这一步才把全精度模型转成量化模型, 并按 joint 段
        # 重建优化器与余弦调度。权重连续、优化器状态从头开始(量化参数本来也不存在)。
        # 条件里原来还有 `and start_ep == 0`, 于是"从 warmup 末尾 ckpt 续训"会跳过
        # 整个 FP->量化 转换: 模型一直是 FP32, 量化参数(d_quant/q_m/t_quant)根本
        # 不存在, 进 joint 第一步 geta.compute_gamma_d 里 torch.cat(qm_list) 直接抛
        # 'expected a non-empty list of Tensors'(11-25 09:44 lr002 臂). 更糟的是不崩时
        # 会静默地"不量化"跑完整个关节段, 结果无意义。续训同样要在交界处转换。
        if defer_quant and ep == warmup:
            # 先释放 warmup 段的优化器/OTO 显存(动量、importance 缓存), 再加量化层。
            # 否则 8GB 卡上旧状态 + 量化模型会顶到 7.9GB, WDDM 开始分页:
            # util 99% 但功耗只有 85W, 每步从 0.17s 掉到 2s(实测 _v2 短测)。
            try:
                del opt, oto
            except Exception:
                pass
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            from only_train_once.quantization.quant_model import model_to_quantize_model
            was_training = model.training
            _calib = (None if args.quant_mode == "weight_only" else trainloader)
            model = model_to_quantize_model(
                model, quant_mode=(QuantizationMode.WEIGHT_ONLY
                                   if args.quant_mode == "weight_only"
                                   else QuantizationMode.WEIGHT_AND_ACTIVATION),
                calib_loader=_calib,
                calib_batches=int(getattr(args, "quant_calib_batches", 8))
                if _calib is not None else 0,
                act_clip_ratio=PAPER_DEFAULTS.get("act_clip_ratio", 1.0),
                act_clip_ratio_map=PAPER_DEFAULTS.get("act_clip_ratio_map"))
            model = model.to(device)
            _apply_act_bypass(model, PAPER_DEFAULTS.get("act_bypass_layers"))
            model.train(was_training)
            # 刚转量化: 立刻把步长锚到 MSE 最优
            _qm_refit_step(model, ep, mode)
            oto, opt = build_optimizer(model, dummy, device, mode, joint, log_dir,
                                       variant=args.variant, lr=args.lr, first_momentum=args.momentum,
                                       lr_quant=args.lr_quant,
                                       weight_decay=args.weight_decay,
                                       importance_criteria=args.importance_criteria,
                                       projection_periods=args.projection_periods,
                                       projection_steps=args.projection_steps,
                                       pruning_steps=args.pruning_steps)
            configure_training_schedule(opt, 0, joint, steps_per_epoch,
                                        prune_shape=shape,
                                        prune_floor=getattr(args, "prune_floor", 0.0),
                                        prune_budget=budget, tag=mode,
                                        prune_end_ratio=getattr(args, "prune_end_ratio", 1.0),
                                        prune_layer_cap=getattr(args, "prune_layer_cap", 0.0),
                                        prune_size_bias=getattr(args, "prune_size_bias", 0.0))
            # T_max 必须覆盖 cooldown: 原先只写 joint, 余弦会在压缩结束那一期
            # 就退到 eta_min, 冷却期等于全程恒定最低 lr, 退火失去意义。
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(joint + cooldown, 1) * steps_per_epoch, eta_min=eta_min)
            _log("QUANT", f"{mode} 热身结束 -> 转为量化模型({args.quant_mode}), "
                          f"优化器与余弦调度按 joint 段重建(权重连续)")
            defer_quant = False
            # 硬校验: 转换后必须能在参数里看到量化参数, 否则宁可停下也不要静默跑
            if not any('d_quant_wt' in n for n, _ in model.named_parameters()):
                raise SystemExit(
                    f"[QUANT] {mode} ep{ep}: FP->量化转换后仍未发现 d_quant_wt 参数, "
                    "joint 段会在没有量化的情况下训练, 已中止")
        # 蒸馏只在 daco 的 joint 段挂载:
        #   baseline 必须保持纯 GETA 才能当对照;
        #   warmup 段还没有"压缩轨迹上的教师", 硬挂等于凭空造教师。
        if (DISTILL_CFG and DISTILL_CFG.get("enabled") and phase == "joint"
                and mode != "baseline" and runtime is None):
            from only_train_once.distillation.runtime import DistillRuntime
            runtime = DistillRuntime(
                DISTILL_CFG, model, criterion, device, args.out,
                args.model, mode,
                model_factory=lambda quantize=True: build_model(
                    args.model, device, quant_mode=args.quant_mode,
                quantize=(want_quant and quantize),
                    img_size=args.img_size)[0],
                val_loader=testloader,
                bn_reset=(lambda _m: reset_bn_stats(
                    _m, bn_loader or trainloader, device,
                    batches=int(getattr(args, "bn_recalib_batches", 300)))),
                log=_log, epochs_total=getattr(args, "epochs", 0) or 0)
            DISTILL_RUNTIME = runtime
            _log("DISTILL", f"运行时已挂载于 ep{ep + 1}(joint 起点, 参数锚点即此刻结构)")
        # I5 有效秩探针装配(只读, 不改训练): 只在蒸馏开 + 该开关打开时生效
        _er = ((DISTILL_CFG or {}).get("diagnostics") or {}).get("effective_rank") or {}
        if (DISTILL_CFG and DISTILL_CFG.get("enabled") and _er.get("enabled")
                and not _REFF_STATE.get("on")):
            _REFF_STATE.update({
                "on": True,
                "every": max(1, int(_er.get("every_steps", 50))),
                "p_star": float(_er.get("p_star", 0.9)),
                "path": os.path.join(args.out, "effective_rank.jsonl"),
                "warn_drop": float(_er.get("warn_drop", 0.3)),
                "peak": None,
                "warn_ep": -1,
            })
            _log("DISTILL", f"[R_EFF] 有效秩探针开启: every={_REFF_STATE['every']} 步, "
                            f"p*={_REFF_STATE['p_star']} -> {_REFF_STATE['path']}")
        if _PROBE is not None:
            try:
                _probe_metrics = collect_metrics(opt)
                _probe_lr = (opt.param_groups[0].get("lr", float("nan"))
                             if getattr(opt, "param_groups", None) else float("nan"))
                _PROBE.run(model, testloader, _probe_metrics, ep + 1, phase, _probe_lr)
            except Exception as e:
                _log("DIAG", f"probe failed at ep{ep + 1}: {type(e).__name__}: {e}")
        if runtime is not None:
            runtime.set_epoch(ep + 1)
        t_ep = time.time()
        # 本期起始 lr: scheduler.step() 在每 step 调用, EPOCH 行打印的是"下一期 lr"
        # (ep60 那条 lr 0.00e+00 实际是 ep61 的值, ep60 全程还在 6.85e-05), 读数容易误判
        # "冻结了但权重还在动"。起始 lr 才说明本期到底还训不训。
        _lr_ep0 = float(opt.param_groups[0].get("lr", float("nan")))
        # 蒸馏在 joint 与 cooldown 段都保留: 教师是压缩前的 FP32 ep100(val 0.8967),
        # 冷却期用它继续监督有助于把精度修回来。结构冻结由剪枝侧保证
        # (commit 加了 curr_pruning_period < pruning_periods, active 集合恒空 -> γ 不衰减)。
        opt._epoch_idx = ep + 1   # 单期降档闸门的 epoch 标记(两条通道共用)
        _commit_lr = (float(getattr(args, "commit_lr_scale", 1.0) or 1.0),
                      int(getattr(args, "commit_lr_epochs", 0) or 0))
        tr_loss, tr_acc = train_one_epoch(
            model, opt, trainloader, criterion, device, ep+1, scheduler,
            runtime=runtime,
            progress=min(1.0, (ep - warmup + 1) / max(joint, 1)) if joint else 0.0,
            phase=phase,
            max_grad_norm=getattr(args, "max_grad_norm", 0.0) or 0.0,
            log_grad_every=getattr(args, "log_grad_norm_every", 0) or 0,
            amp=(bool(getattr(args, "amp", False)) and phase == "warmup"),
            bn_imm=(({"loader": bn_loader, "batches": int(getattr(args, "bn_recalib_batches", 300))})
                    if (bool(getattr(args, "bn_immediate_recalib", False)) and bn_loader is not None
                        and phase == "joint") else None),
            commit_lr=_commit_lr)
        if float(_commit_lr[0]) != 1.0 and getattr(opt, "_commit_lr_active", False) \
                and (ep + 1) > int(getattr(opt, "_commit_lr_until", 0)):
            for _g in opt.param_groups:
                _g["lr"] = _g["lr"] / float(_commit_lr[0])
            opt._commit_lr_active = False
            _log("LRDN", "ep%d commit-lr 冷却结束, lr 除回 ×%.2f"
                 % (ep + 1, float(_commit_lr[0])))
        if phase == "joint" and mode != "baseline" and hasattr(opt, "rcajs"):
            wt_hit, act_hit = rcajs_phi_scheduler(
                opt, cfg["phi_b_threshold"],
                PAPER_DEFAULTS["bit_reduction"],
                PAPER_DEFAULTS["min_bit_wt"],
                phi_a_threshold=cfg.get("phi_a_threshold"),
                min_bit_act=PAPER_DEFAULTS["min_bit_act"],
                bit_drop_cap=PAPER_DEFAULTS.get("bit_drop_cap"),
                bit_drop_interval=PAPER_DEFAULTS.get("bit_drop_interval", 1))
            if wt_hit or act_hit:
                _log("BIT", f"{mode} ep{ep + 1} 位宽下台阶 "
                            f"max_bit_wt{'↓' if wt_hit else '='}"
                            f"{opt.max_bit_wt} "
                            f"max_bit_act{'↓' if act_hit else '='}"
                            f"{opt.max_bit_act}")
        # BN 统计只在"结构真的变了"(commit)之后才失配, 所以按事件触发而不是每期重估。
        # 对照证据(abl_bn3 每期重估 120): ep3 0.5164 vs abl_grid3 0.6969 —— 每期用
        # momentum=None 直接累计, 会把训练中一直在更新的 running stats 整个覆盖成
        # "当前权重下的精确统计", 反而丢掉滑动平均的平滑作用, 越到后期越吃亏。
        # 现在只在 commit 后做一次, 且用无增强图(bn_loader) + 300 batch 提统计量精度,
        # 重估后 reset_bn_stats 内部已把 momentum 恢复成 0.1。
        #
        # 例外: cooldown 段结构已经冻结、commit 永不触发, 事件型重估等于整段失效;
        # 而 cooldown 的 lr 仍在最高档, 支集固定 + 量化权重下激活分布会持续漂移,
        # running stats 只能靠 momentum=0.1 的滑动平均去追, 追不上就出现
        # "train 稳、val 崩" 的假崩(实测 C0-B8 ep53 0.3584; RKD-B8 ep51 0.5525 -> ep53 0.2273)。
        # 所以给 cooldown 单独开一条开关, 按 epoch 用同样的无增强 bn_loader 重估。
        _bn_event = (phase == "joint"
                     and getattr(opt, "_bn_recalib_needed", False))
        _bn_cooldown = (phase == "cooldown"
                        and bool(getattr(args, "bn_recalib_cooldown", False)))
        if (_bn_event or _bn_cooldown) and not getattr(args, "no_bn_recalib", False):
            _n_bn = reset_bn_stats(
                model, bn_loader or trainloader, device,
                batches=int(getattr(args, "bn_recalib_batches", 300)))
            opt._bn_recalib_needed = False
            if _n_bn:
                _tag = "commit 后" if _bn_event else "cooldown 期"
                _req = int(getattr(args, "bn_recalib_batches", 300))
                _log("BN", f"{mode} ep{ep + 1} {_tag} BN 重估({_n_bn}/{_req} batch) 后 eval")
        v_loss, v_acc = evaluate(model, testloader, criterion, device)
        # [bn-eval-dual] 原样 reading(记入 history/plateau) + BN 重估 reading(只读不写)。
        # ramp 期(逐期 commit) running stats 会失配, 实测同一 ckpt 原样 0.12 vs 重估 0.80
        # ("假崩", 见 VERIFY 208)。重估完立刻还原 BN 缓冲, 保证训练轨迹不变。
        v_acc_bn = None
        if getattr(args, "bn_eval_dual", False) and (bn_loader is not None):
            # [RNG 隔离] dual 段多跑 200 batch 前向 + 10000 张 eval, 会消耗主进程
            # torch RNG; num_workers>0 时增强种子由主进程 RNG 派生 -> 训练轨迹被改。
            # 实测同一配置 8 期: 无 dual 0.8750, 有 dual 0.8805(+0.55pt, 伪增益)。
            # 这里保存/复原 RNG, 使 dual 真正"只读"。
            _rng_cpu = torch.get_rng_state()
            _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            _snap = [(mm, mm.running_mean.clone(), mm.running_var.clone(),
                      getattr(mm, "num_batches_tracked", None))
                     for mm in model.modules() if isinstance(mm, nn.BatchNorm2d)]
            try:
                _n_dual = reset_bn_stats(
                    model, bn_loader, device,
                    batches=int(getattr(args, "bn_eval_dual_batches", 200)))
                _, v_acc_bn = evaluate(model, testloader, criterion, device)
            finally:
                for mm, rm, rv, nb in _snap:
                    mm.running_mean.copy_(rm)
                    mm.running_var.copy_(rv)
                    if nb is not None and getattr(mm, "num_batches_tracked", None) is not None:
                        mm.num_batches_tracked.copy_(nb)
                torch.set_rng_state(_rng_cpu)
                if _rng_cuda is not None:
                    torch.cuda.set_rng_state_all(_rng_cuda)
            _log("BN", f"{mode} ep{ep + 1} dual val_asis={v_acc:.4f} "
                       f"val_bn={v_acc_bn:.4f} d={v_acc_bn - v_acc:+.4f} ({_n_dual} batch)")
        m = collect_metrics(opt)
        # 每期回传可观测量给 RCAJS 减速守卫（acc 用百分点、bit 用平均位宽）。
        # 守卫默认关闭；配置 compression.prune_guard.enabled 后才生效。
        _rj = getattr(opt, "rcajs", None)
        if _rj is not None:
            if not getattr(_rj, "_guard_configured", False):
                _rj.configure_guard_from_args(args)
                _rj._guard_configured = True
            _pid = getattr(opt, "curr_pruning_period", -1)
            _rj.report_signal("acc", v_acc * 100.0, period=_pid)
            _rj.report_signal("bit", m.get("avg_wb", 0.0), period=_pid)
        if runtime is not None:
            runtime.flush_teacher_signals(
                ep + 1, student_acc=tr_acc,
                sparsity=m.get("group_sparsity"), val_acc=v_acc)
        # 提取类别原型（prototypes_max_samples <= 0 时整段关闭: 正式跑不需要每期
        # 再花 5000 张前向算 t-SNE 原型, 与 val 的 5000 张同量级）
        if args.prototypes_max_samples > 0:
            protos = extract_class_prototypes(model, testloader, device, feat_target,
                                              max_samples=args.prototypes_max_samples,
                                              num_classes=args.num_classes)
            prototypes_seq.append(protos)

        _log("EPOCH", f"{mode:<8} {ep + 1:3d}/{total} {phase:<6} "
                      f"| loss {tr_loss:6.4f}/{v_loss:6.4f} "
                      f"| acc {tr_acc:.4f}/{v_acc:.4f} "
                      f"| spars {m['group_sparsity']:.4f} "
                      f"| bit {m['avg_wb']:5.2f}/{m['avg_ab']:5.2f} "
                      f"| CR {m['cr_bops']:6.2f}x "
                      f"| lr {_lr_ep0:.2e}->{opt.param_groups[0]['lr']:.2e} "
                      f"{('| valbn %.4f ' % v_acc_bn) if v_acc_bn is not None else ''}"
                      f"| {time.time() - t_ep:.0f}s")
        _log_qparam(opt, mode, ep + 1)

        history["epoch"].append(ep + 1)
        history["phase"].append(phase)
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(v_acc, 4))
        history.setdefault("val_acc_bn", []).append(
            None if v_acc_bn is None else round(v_acc_bn, 4))
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["prune_ratio"].append(round(m["prune_ratio"], 4))
        history["avg_weight_bit"].append(round(m["avg_wb"], 2))
        history["avg_act_bit"].append(round(m["avg_ab"], 2))
        history["cr_bops"].append(round(m["cr_bops"], 2))
        history["group_sparsity"].append(round(m["group_sparsity"], 4))
        history["bit_compress"].append(round(m["bit_compress"], 2))
        history["overall_compress"].append(round(m["overall_compress"], 2))
        history["lr"].append(round(opt.param_groups[0]["lr"], 6))

        # 增量落盘: 每个 epoch 结束立即写盘。
        # 原先只在训练全部结束后才 np.save, 一旦中途中断(崩溃/手动停止)则
        # 几小时的原型数据全部丢失, 改图只能重跑。改为逐 epoch 覆盖写后,
        # 任何时刻磁盘上都有"到目前为止"的完整可画图数据。
        _flush_epoch_artifacts(args, mode, history, prototypes_seq)

        # 断点续训: latest 每 epoch 覆盖(单份约 3.5MB), 另每 ckpt_every 存快照。
        # 放在 flush 之后, 保证 ckpt 与已落盘的 history 一致。
        _save_ckpt(latest_ckpt, model, opt, scheduler, ep + 1,
                   history, prototypes_seq, total)
        if args.ckpt_every > 0 and (ep + 1) % args.ckpt_every == 0:
            _save_ckpt(os.path.join(ckpt_dir, f"{args.model}_{mode}_ep{ep+1}.pt"),
                       model, opt, scheduler, ep + 1, history, prototypes_seq, total,
                       full_proto=False)

    elapsed = time.time() - t0
    m_final = collect_metrics(opt)

    proto_path = None  # prototypes 关闭时也要有定义(否则 result 里引用会 UnboundLocal)
    # 保存原型序列 (num_epochs, 10, D)
    if prototypes_seq:
        proto_arr = np.stack(prototypes_seq, axis=0)  # (T, 10, D)
        proto_path = os.path.join(args.out, "prototypes", f"{args.model}_{mode}_protos.npy")
        os.makedirs(os.path.dirname(proto_path), exist_ok=True)
        np.save(proto_path, proto_arr.astype(np.float32))
        _log("PROTO", f"{mode} {proto_arr.shape} -> {proto_path}")
    else:
        _log("PROTO", f"{mode} 原型序列已关闭 (prototypes_max_samples<=0)")

    # 保存最终 checkpoint
    ckpt_dir = os.path.join(args.out, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.model}_{mode}_final.pt")
    torch.save({"model_state_dict": model.state_dict(),
                "val_acc": history["val_acc"][-1],
                "history": history}, ckpt_path)
    _log("CKPT", f"{mode} -> {ckpt_path}")

    # [平台期口径] 剪枝跨多期投放时, 裸 best_acc 会被"剪枝未完成"的早期 epoch 污染
    # (见 docs/VERIFY_LIST.md 196.1)。这里额外给一个 platform best:
    # 取 prune_ratio 首次进入终值 +-0.003 之后的最高 val_acc。
    _pr = history.get("prune_ratio") or []
    _va = history["val_acc"]
    _pl_onset = None
    if _pr:
        _fin_pr = _pr[-1]
        for _i, _v in enumerate(_pr):
            if _v is not None and abs(_v - _fin_pr) <= 0.003:
                _pl_onset = _i
                break
    best_plateau_acc = (round(max(_va[_pl_onset:]), 4)
                        if _pl_onset is not None and _pl_onset < len(_va) else None)

    result = {
        "experiment": f"{args.model}_{mode}",
        "mode": mode,
        "model": args.model,
        "warmup_epochs": warmup,
        "joint_epochs": joint,
        "total_epochs": total,
        "best_val_acc": round(max(history["val_acc"]), 4),
        "final_val_acc": history["val_acc"][-1],
        "best_plateau_acc": best_plateau_acc,
        "final_prune_ratio": m_final["prune_ratio"],
        "final_avg_weight_bit": round(m_final["avg_wb"], 2),
        "final_avg_act_bit": round(m_final["avg_ab"], 2),
        "final_cr_bops": round(m_final["cr_bops"], 2),
        "final_overall_compress": round(m_final["overall_compress"], 2),
        "elapsed_minutes": round(elapsed / 60, 2),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": ckpt_path,
        "proto_path": proto_path,
        "history": history,
    }
    _pl_txt = "na" if best_plateau_acc is None else f"{best_plateau_acc}"
    _log("DONE", f"{mode} best_acc={result['best_val_acc']} "
                 f"plateau_acc={_pl_txt} "
                 f"final_acc={result['final_val_acc']} "
                 f"spars={result['final_prune_ratio']:.4f} "
                 f"w_bit={result['final_avg_weight_bit']} "
                 f"CR_old={result['final_overall_compress']}x "
                 f"CR_bops={result.get('final_cr_bops')}x "
                 f"耗时={elapsed/60:.1f}min")
    return result


def save_result(result, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{result['mode']}.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    csv_path = os.path.join(out_dir, "comparison_summary.csv")
    fields = ["experiment", "mode", "model", "warmup_epochs", "joint_epochs",
              "total_epochs", "best_val_acc", "final_val_acc",
              "final_prune_ratio", "final_avg_weight_bit",
              "final_overall_compress", "elapsed_minutes", "timestamp"]
    # [平台期口径] 主表已改用 plateau_acc, 但历史 csv 表头只有 13 列(best_acc 口径)。
    # 新文件在末尾补一列; 已存在的老文件沿用其原表头, 避免列错位(extrasaction 丢掉新列)。
    exists = os.path.exists(csv_path)
    write_fields = fields
    if exists:
        try:
            with open(csv_path, "r", newline="", encoding="utf-8") as _r:
                _hdr = next(csv.reader(_r), None)
            if _hdr:
                write_fields = _hdr
        except Exception:
            pass
    else:
        write_fields = fields + ["best_plateau_acc"]
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=write_fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(result)


# yaml 顶层键 → argparse dest
_YAML_TO_ARG = {
    "model": "model", "modes": "modes", "epochs": "epochs",
    "device": "device",
    "num_classes": "num_classes", "img_size": "img_size",
    "warmup_epochs": "warmup_epochs", "cooldown_epochs": "cooldown_epochs",
    "seed": "seed", "out": "out",
    "ckpt_every": "ckpt_every", "lr": "lr", "variant": "variant",
    "momentum": "momentum",
    "lr_eta_min_ratio": "lr_eta_min_ratio",
    "prune_shape": "prune_shape", "prune_floor": "prune_floor",
    "prune_budget": "prune_budget", "root": "root",
    "prune_size_bias": "prune_size_bias",
    # 2026-11-30 审计(3.3): 这两个键原先只能命令行传, yaml 写了会被当未知键忽略
    "prune_end_ratio": "prune_end_ratio",
    "prune_layer_cap": "prune_layer_cap",
    "deterministic": "deterministic", "quant_mode": "quant_mode",
    "amp": "amp",
    # optimizer 块
    "lr_quant": "lr_quant", "weight_decay": "weight_decay",
    "importance_criteria": "importance_criteria",
    "projection_periods": "projection_periods",
    "projection_steps": "projection_steps", "pruning_steps": "pruning_steps",
    "max_grad_norm": "max_grad_norm", "log_grad_norm_every": "log_grad_norm_every",
    # 续训: 允许写在 yaml 里, 这样"起一个实验=改 yaml"成立(命令行 --resume-from 优先级更高)
    "resume_from": "resume_from", "resume": "resume",
    "init_from": "init_from",
    # cooldown 段 BN 重估开关: 结构冻结后 commit 不触发, 事件型重估会整段失效
    "bn_recalib_cooldown": "bn_recalib_cooldown",
    # P2 分叉: 续训时替换学习率起点(同一个 ckpt 换 lr 走完剩余期), 见 _resume_from 之后
    "lr_override_on_resume": "lr_override_on_resume",
    # 2026-11-30 审计补齐: 这些开关原来只能命令行传, 于是"配置文件不完整"——
    # 同一份 yaml 少传一个 flag 就是另一支实验(例如 --no-bn-recalib / --bn-eval-dual)。
    "no_bn_recalib": "no_bn_recalib",
    "bn_immediate_recalib": "bn_immediate_recalib",
    "bn_recalib_bs": "bn_recalib_bs",
    "bn_eval_dual": "bn_eval_dual",
    "bn_eval_dual_batches": "bn_eval_dual_batches",
    "commit_lr_scale": "commit_lr_scale",
    "commit_lr_epochs": "commit_lr_epochs",
    "quant_calib_batches": "quant_calib_batches",
    "fanin_rescale": "fanin_rescale",
    "fanin_probe_steps": "fanin_probe_steps",
    "fanin_max_scale": "fanin_max_scale",
    "cudnn_benchmark": "cudnn_benchmark",
    "no_tf32": "no_tf32",
    # 覆盖 / 严格模式也进 yaml：一个实验的全部行为必须能从配置文件还原
    "overwrite": "overwrite", "strict_config": "strict_config",
}

# yaml 里允许出现但不是顶层标量的块
_YAML_BLOCKS = {
    "dataset", "optimizer", "prototypes", "debug", "logging",
    "compression", "distill", "distill_overrides", "baseline_override",
    "set_distill",
}


def _find_distill_overrides(argv):
    """扫描命令行里的 --set-distill 'path=value'(可重复)。

    _apply_config 在 argparse 建好之前就要用到覆盖值, 所以这里单独扫一遍 argv;
    main() 的解析器里也注册了同名参数, 否则最终 parse_args 会因未知参数报错。
    """
    out = []
    for i, a in enumerate(argv):
        if a == "--set-distill" and i + 1 < len(argv):
            out.append(argv[i + 1])
        elif a.startswith("--set-distill="):
            out.append(a.split("=", 1)[1])
    return out


class _SchemaError(ValueError):
    """配置文件 schema 冲突: 新旧写法混用, 或分组块里出现未知键。"""


# 规范入口: 2026-11 起用这六个分组块, 历史扁平键继续兼容(会点名 [LEGACY])。
_SCHEMA_GROUPS = ("run", "schedule", "optim", "compact", "data", "log")

_SCHEDULE_MAP = {"joint": "epochs", "warmup": "warmup_epochs",
                 "cooldown": "cooldown_epochs", "lr": "lr",
                 "eta_min_ratio": "lr_eta_min_ratio", "variant": "variant",
                 "momentum": "momentum", "seed": "seed",
                 "deterministic": "deterministic"}
_RUN_MAP = {
    # 规范入口 run 块 = 所有"怎么跑"的开关键；每键只允许一个归属处（见 _used 冲突检查）。
    "out": "out", "ckpt_every": "ckpt_every", "device": "device",
    "amp": "amp", "root": "root",
    "overwrite": "overwrite", "strict_config": "strict_config",
    "cudnn_benchmark": "cudnn_benchmark", "no_tf32": "no_tf32",
    # 续训 / 起点（命令行 --resume-from 仍可临时覆盖）
    "resume": "resume", "resume_from": "resume_from", "init_from": "init_from",
    "lr_override_on_resume": "lr_override_on_resume",
    # BN 重估 / commit 学习率 / 量化标定 / 存活通道补偿：同属"怎么跑"
    "bn_recalib_cooldown": "bn_recalib_cooldown",
    "no_bn_recalib": "no_bn_recalib",
    "bn_immediate_recalib": "bn_immediate_recalib",
    "bn_recalib_bs": "bn_recalib_bs",
    "bn_eval_dual": "bn_eval_dual",
    "bn_eval_dual_batches": "bn_eval_dual_batches",
    "commit_lr_scale": "commit_lr_scale",
    "commit_lr_epochs": "commit_lr_epochs",
    "quant_calib_batches": "quant_calib_batches",
    "fanin_rescale": "fanin_rescale",
    "fanin_probe_steps": "fanin_probe_steps",
    "fanin_max_scale": "fanin_max_scale",
}
# run 块拥有的扁平键（写块就不许再写这些扁平键，否则冲突）
_RUN_FLAT = tuple(sorted(set(_RUN_MAP.values())))
_OPTIM_MAP = {"weight_decay": "weight_decay", "lr_quant": "lr_quant",
              "importance_criteria": "importance_criteria",
              "projection_periods": "projection_periods",
              "projection_steps": "projection_steps",
              "pruning_steps": "pruning_steps",
              "max_grad_norm": "max_grad_norm",
              "log_grad_norm_every": "log_grad_norm_every"}
_DATA_MAP = {"batch_size": "batch_size", "num_workers": "num_workers",
             "eval_batch_size": "eval_batch_size", "norm": "norm"}
_BIT_KEYS = ("mode", "weight", "min_wt", "max_wt", "min_act", "max_act")
_CTRL_KEYS = ("phi_a", "phi_b", "kappa", "W", "beta_p",
              "noise_init", "noise_ratio", "pulse")


def _normalize_schema(cfg, path=""):
    """把分组 schema 归一化成历史扁平键, 并做混用/未知键检查。

    设计原则:
      · 分组块是"规范入口", 写了分组块就不允许同一字段再写扁平键(直接报错);
      · 扁平键继续可用(172 个历史配置不迁移也能跑), 但会在 [CONFIG][LEGACY] 点名;
      · 分组块内出现未知键 -> 报错并给出形近合法键, 不做静默忽略。
    """
    notes = []
    legacy = [k for k in ("epochs", "warmup_epochs", "cooldown_epochs", "lr",
                          "variant", "momentum", "lr_eta_min_ratio", "prune_shape",
                          "prune_floor", "prune_budget", "dataset", "optimizer",
                          "compression", "logging", "out", "ckpt_every")
              if k in cfg]

    def _used(block, keys):
        if block not in cfg:
            return
        hit = [k for k in keys if k in cfg]
        if hit:
            raise _SchemaError(
                f"配置里同时出现 {block} 块与扁平键 {hit}: 同一字段请只写一处")

    _used("schedule", ("epochs", "warmup_epochs", "cooldown_epochs", "lr",
                       "variant", "momentum", "lr_eta_min_ratio", "seed",
                       "deterministic"))
    _used("run", _RUN_FLAT)
    _used("optim", ("optimizer",))
    _used("data", ("dataset",))
    _used("compact", ("prune_shape", "prune_floor", "prune_budget",
                      "prune_end_ratio", "prune_layer_cap", "prune_size_bias",
                      "compression"))
    _used("log", ("logging",))

    out = dict(cfg)

    sch = cfg.get("schedule")
    if isinstance(sch, dict):
        for k, v in sch.items():
            if k not in _SCHEDULE_MAP:
                near = difflib.get_close_matches(k, list(_SCHEDULE_MAP), n=3, cutoff=0.6)
                raise _SchemaError(f"schedule.{k} 不是合法键, 形近: {near}")
            out[_SCHEDULE_MAP[k]] = v
        out.pop("schedule")

    run = cfg.get("run")
    if isinstance(run, dict):
        for k, v in run.items():
            if k not in _RUN_MAP:
                near = difflib.get_close_matches(k, list(_RUN_MAP), n=3, cutoff=0.6)
                raise _SchemaError(f"run.{k} 不是合法键, 形近: {near}")
            out[_RUN_MAP[k]] = v
        out.pop("run")

    opt = cfg.get("optim")
    if isinstance(opt, dict):
        blk = dict(out.get("optimizer") or {})
        for k, v in opt.items():
            if k not in _OPTIM_MAP:
                near = difflib.get_close_matches(k, list(_OPTIM_MAP), n=3, cutoff=0.6)
                raise _SchemaError(f"optim.{k} 不是合法键, 形近: {near}")
            blk[_OPTIM_MAP[k]] = v
        out["optimizer"] = blk
        out.pop("optim")

    dat = cfg.get("data")
    if isinstance(dat, dict):
        ds = dict(out.get("dataset") or {})
        for k, v in dat.items():
            if k in _DATA_MAP:
                if k == "norm":
                    ds["norm"] = v
                else:
                    ds[_DATA_MAP[k]] = v
            elif k == "name":
                ds["name"] = v
            elif k == "root":
                ds["data_dir"] = v
            elif k == "augmentation":
                ds["augmentation"] = dict(ds.get("augmentation") or {}, **(v or {}))
            elif k == "subsets":
                sub = dict(v or {})
                if sub.get("eval") is not None:
                    ds["eval_subset"] = int(sub["eval"])
                if sub.get("bn") is not None:
                    ds["bn_subset"] = int(sub["bn"])
                if sub.get("train") is not None:
                    ds["train_subset"] = int(sub["train"])
            else:
                near = difflib.get_close_matches(
                    k, ["name", "root", "batch_size", "eval_batch_size",
                        "num_workers", "augmentation", "subsets", "norm"],
                    n=3, cutoff=0.6)
                raise _SchemaError(f"data.{k} 不是合法键, 形近: {near}")
        out["dataset"] = ds
        out.pop("data")

    comp = cfg.get("compact")
    if isinstance(comp, dict):
        blk = dict(out.get("compression") or {})
        for k, v in comp.items():
            if k == "sparsity":
                blk["target_group_sparsity"] = v
            elif k == "budget":
                out["prune_budget"] = v
            elif k == "shape":
                out["prune_shape"] = v
            elif k == "floor":
                out["prune_floor"] = v
            elif k == "quant":
                out["quant_mode"] = v
            elif k == "bit":
                bit = dict(v or {})
                unknown = [b for b in bit if b not in _BIT_KEYS]
                if unknown:
                    raise _SchemaError(f"compact.bit 未知键 {unknown}, 合法 {_BIT_KEYS}")
                mode = str(bit.get("mode", "auto"))
                if mode not in ("auto", "fixed"):
                    raise _SchemaError(f"compact.bit.mode={mode!r} 只能是 auto|fixed")
                if mode == "fixed":
                    wbits = int(bit.get("weight", 8))
                    blk["fixed_bit_wt"] = wbits
                    blk["min_bit_wt"] = wbits
                    blk["max_bit_wt"] = wbits
                    blk["bit_reduction"] = 0
                else:
                    blk["bit_reduction"] = 1
                    blk["min_bit_wt"] = int(bit.get("min_wt", 4))
                    blk["max_bit_wt"] = int(bit.get("max_wt", 16))
                if bit.get("min_act") is not None:
                    blk["min_bit_act"] = int(bit["min_act"])
                if bit.get("max_act") is not None:
                    blk["max_bit_act"] = int(bit["max_act"])
            elif k == "ctrl":
                ctrl = dict(v or {})
                unknown = [c for c in ctrl if c not in _CTRL_KEYS]
                if unknown:
                    raise _SchemaError(f"compact.ctrl 未知键 {unknown}, 合法 {_CTRL_KEYS}")
                keymap = {"phi_a": "phi_a_threshold", "phi_b": "phi_b_threshold",
                          "noise_init": "diffusion_noise_init",
                          "noise_ratio": "diffusion_noise_ratio"}
                for c, cv in ctrl.items():
                    blk[keymap.get(c, c)] = cv
            elif k == "end_ratio":
                out["prune_end_ratio"] = v
            elif k == "layer_cap":
                out["prune_layer_cap"] = v
            elif k == "size_bias":
                out["prune_size_bias"] = v
            else:
                raise _SchemaError(
                    f"compact.{k} 不是合法键, 合法: sparsity/budget/"
                    f"shape/floor/end_ratio/layer_cap/size_bias/quant/bit/ctrl")
        out["compression"] = blk
        out.pop("compact")

    lg = cfg.get("log")
    if isinstance(lg, dict):
        logging_blk = dict(out.get("logging") or {})
        dbg = dict(out.get("debug") or {})
        for k, v in lg.items():
            if k in ("level", "file"):
                logging_blk[k] = v
            elif k == "taps":
                taps = dict(v or {})
                known = set(__import__("only_train_once.utils.log_switches",
                             fromlist=["DEFAULTS"]).DEFAULTS)
                bad = [t for t in taps if str(t).lower() not in known]
                if bad:
                    raise _SchemaError(
                        f"log.taps 出现未知开关 {bad}, 合法: {sorted(known)}")
                dbg.setdefault("log", {})
                for tag, lvl in taps.items():
                    dbg["log"][str(tag).lower()] = lvl
            else:
                raise _SchemaError(f"log.{k} 不是合法键, 合法: level/file/taps")
        out["logging"] = logging_blk
        out["debug"] = dbg
        out.pop("log")

    if legacy:
        notes.append("配置仍在用扁平键(兼容但非规范入口): %s" % sorted(legacy))
    return out, notes


def _check_out_collision(cfg_path, out_val):
    """同名 out 被多个配置引用 -> 结果无法归属, 这里点名所有冲突配置。"""
    if not out_val:
        return None
    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    hits = []
    for fn in sorted(os.listdir(cfg_dir)):
        if not fn.endswith((".yaml", ".yml")):
            continue
        p2 = os.path.join(cfg_dir, fn)
        if os.path.abspath(p2) == os.path.abspath(cfg_path):
            continue
        try:
            txt = io.open(p2, encoding="utf-8").read()
        except Exception:
            continue
        o1 = re.search(r"^out:\s*(\S+)", txt, re.M)
        o2 = re.search(r"^\s+out:\s*(\S+)", txt, re.M)   # run.out
        cand = None
        if o1:
            cand = o1.group(1)
        elif o2:
            cand = o2.group(1)
        if cand and cand.strip() == str(out_val).strip():
            hits.append(fn)
    return hits or None



def _apply_config(p):
    """加载 YAML 并转成 argparse 默认值; compression 块直接写入 PAPER_DEFAULTS。

    优先级: 命令行 > yaml > 内置默认值。
    这样 `python train.py cfg.yaml --quick-test` 依然可以临时覆盖。
    """
    cfg_path = _CONFIG_PATH
    if not cfg_path:
        return p.parse_args()
    if not os.path.exists(cfg_path):
        p.error(f"配置文件不存在: {cfg_path}")
    try:
        import yaml
        # PyYAML 默认允许重复键(后一个静默覆盖前一个)。实测踩过: 生成配置时把
        # `warmup_epochs: 0` 误写成 `epochs: 0`, 于是 epochs 被覆盖成 0 而没有报错。
        # 这里用严格一点的 loader, 重复键直接失败。
        class _StrictLoader(yaml.SafeLoader):
            pass

        def _construct_mapping(loader, node, deep=False):
            mapping = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping", node.start_mark,
                        f"发现重复键 '{key}'", key_node.start_mark)
                mapping[key] = loader.construct_object(value_node, deep=deep)
            return mapping

        _StrictLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.load(f, Loader=_StrictLoader) or {}
    except yaml.constructor.ConstructorError as e:      # noqa: F821  (yaml 在上面才导入)
        p.error(f"配置文件 {cfg_path} 有重复键, 后一个会静默覆盖前一个: {e}")
    except Exception as e:  # noqa: BLE001
        p.error(f"解析配置文件失败 {cfg_path}: {e}")

    # ---- 分组 schema 归一化(规范入口) ----
    try:
        cfg, _norm_notes = _normalize_schema(cfg, cfg_path)
    except _SchemaError as _e:
        p.error(f"配置 schema 冲突 {cfg_path}: {_e}")
    for _n in _norm_notes:
        _log("CONFIG", "[LEGACY] " + _n)
    _oc = _check_out_collision(cfg_path, cfg.get("out") or (cfg.get("run") or {}).get("out"))
    if _oc:
        _log("CONFIG", f"[WARN] out 与其它配置重复, 结果会互相覆盖: {_oc}")
    defaults = {}
    # model 既支持老写法 `model: resnet20`, 也支持块写法:
    #   model: {name: resnet18_imagenet, num_classes: 1000, img_size: 224, norm: imagenet}
    mdl = cfg.get("model")
    if isinstance(mdl, dict):
        if mdl.get("name"):
            defaults["model"] = str(mdl["name"])
        for _k in ("num_classes", "img_size"):
            if mdl.get(_k) is not None:
                defaults[_k] = int(mdl[_k])
        _preset = mdl.get("norm") or ((mdl.get("normalization") or {}).get("preset"))
        if _preset:
            if _preset not in NORM_PRESETS:
                p.error(f"model.norm 只能是 {sorted(NORM_PRESETS)}, got {_preset!r}")
            defaults["norm_mean"] = list(NORM_PRESETS[_preset]["mean"])
            defaults["norm_std"] = list(NORM_PRESETS[_preset]["std"])
        _mnorm = mdl.get("normalization") or {}
        if _mnorm.get("mean"):
            defaults["norm_mean"] = [float(x) for x in _mnorm["mean"]]
        if _mnorm.get("std"):
            defaults["norm_std"] = [float(x) for x in _mnorm["std"]]
    for k, v in cfg.items():
        if k == "model" and isinstance(v, dict):
            continue
        if k in _YAML_TO_ARG and v is not None:
            defaults[_YAML_TO_ARG[k]] = v
    ds = cfg.get("dataset") or {}
    if ds.get("data_dir"):
        defaults["data_dir"] = ds["data_dir"]
    if ds.get("batch_size") is not None:
        defaults["batch_size"] = int(ds["batch_size"])
    if ds.get("num_workers") is not None:
        defaults["num_workers"] = int(ds["num_workers"])
    if ds.get("eval_batch_size") is not None:
        defaults["eval_batch_size"] = int(ds["eval_batch_size"])
    norm = ds.get("normalization") or {}
    if norm.get("mean"):
        defaults["norm_mean"] = [float(x) for x in norm["mean"]]
    if norm.get("std"):
        defaults["norm_std"] = [float(x) for x in norm["std"]]
    # 数据入口/尺寸: yaml 里也可写 dataset.name / img_size / num_classes / *_subset
    if ds.get("name"):
        defaults["dataset"] = str(ds["name"])
        if str(ds["name"]).lower() not in ("cifar10", "imagenet"):
            p.error(f"dataset.name 只能是 cifar10 / imagenet, got {ds['name']!r}")
    if ds.get("norm"):
        _pn = str(ds["norm"])
        if _pn not in NORM_PRESETS:
            p.error(f"dataset.norm 只能是 {sorted(NORM_PRESETS)}, got {_pn!r}")
        defaults["norm_mean"] = list(NORM_PRESETS[_pn]["mean"])
        defaults["norm_std"] = list(NORM_PRESETS[_pn]["std"])
    for _k in ("img_size", "num_classes", "train_subset", "eval_subset", "bn_subset"):
        if ds.get(_k) is not None:
            defaults[_k] = int(ds[_k])
    aug = ds.get("augmentation") or {}
    if aug.get("random_crop_padding") is not None:
        defaults["crop_padding"] = int(aug["random_crop_padding"])
    if aug.get("random_horizontal_flip") is not None:
        defaults["hflip"] = bool(aug["random_horizontal_flip"])

    # optimizer 块 (学习率细项 / 重要性标准 / 投影与剪枝步数)
    opt_blk = cfg.get("optimizer") or {}
    for k, v in opt_blk.items():
        if k in _YAML_TO_ARG and v is not None:
            defaults[_YAML_TO_ARG[k]] = v

    # prototypes 块
    pr = cfg.get("prototypes") or {}
    if pr.get("max_samples") is not None:
        defaults["prototypes_max_samples"] = int(pr["max_samples"])

    # debug 块 (等价于命令行 --random-data / --quick-test / --legacy-data)
    dbg = cfg.get("debug") or {}
    for k in ("random_data", "quick_test", "legacy_data"):
        if dbg.get(k) is not None:
            defaults[k] = bool(dbg[k])
    # 日志开关: debug.log 段控制 DACO 各子系统诊断日志的档位(info/debug/off)。
    # 这一步只是"把档位写进注册表", 调用点用 on() 短路, 关闭时不拼字符串。
    try:
        from only_train_once.utils.log_switches import setup as _log_setup
        from only_train_once.utils.log_switches import current as _log_current
        _log_setup(dbg)
        # 把开关装成 logging Filter: 关闭的 [DACO][TAG] 日志在 handler 层就被挡住,
        # 不必逐个调用点改代码, 也不会因为某处漏改而刷屏。
        try:
            from only_train_once.utils.log_switches import install_all as _log_install
            _log_install()
        except Exception:
            pass
        _tab = _log_current()
        print("[CONFIG] 日志开关: " + " ".join(
            "%s=%s" % (k, v) for k, v in sorted(_tab.items()) if v != "info"), flush=True)
    except Exception as _e:
        _log("CONFIG", "[WARN] 日志开关初始化失败, 按默认档位: %s" % _e)

    # 未识别的顶层键会被静默忽略(历史坑: resume_from 曾写在 yaml 里没生效), 这里显式点名
    unknown = [k for k in cfg if k not in _YAML_TO_ARG and k not in _YAML_BLOCKS]
    if unknown:
        _log("CONFIG", f"[WARN] {cfg_path} 有未识别的顶层键, 已忽略: {sorted(unknown)}")

    p.set_defaults(**defaults)

    comp = cfg.get("compression") or {}
    applied = {}
    for k, v in comp.items():
        if k in PAPER_DEFAULTS and v is not None:
            PAPER_DEFAULTS[k] = v
            applied[k] = v
    comp_unknown = [k for k in comp if k not in PAPER_DEFAULTS]
    if comp_unknown:
        _log("CONFIG", f"[WARN] compression 块有未识别的键, 已忽略: {sorted(comp_unknown)}")

    # 严格模式(可选): 未知键从"WARN 后静默忽略"升级成硬错。
    # 背景: quant4_actfreeze_c1w8a8 的 compression.qm_act_mode 全仓无引用,
    # 冻结从未生效, 但结论是按"生效过"用的 —— 这类静默无效必须能被一条命令拦住。
    _strict = ("--strict-config" in sys.argv[1:]
               or bool((cfg.get("debug") or {}).get("strict_config")))
    if _strict:
        _bad = list(unknown) + [("compression." + k) for k in comp_unknown]
        if _bad:
            p.error("%s 严格模式: %s 这些键写了不会生效(未知键), 请删掉或补进白名单"
                    % (cfg_path, _bad))

    # 固定位宽要在落盘 run_config.yaml 之前生效, 否则快照里会留下
    # max_bit_wt=16 与 fixed_bit_wt=8 并存的矛盾配置。
    fixed_bit = PAPER_DEFAULTS.get("fixed_bit_wt")
    if fixed_bit is not None:
        fixed_bit = int(fixed_bit)
        if not (2 <= fixed_bit <= 16):
            p.error(f"compression.fixed_bit_wt 必须在 [2,16], got {fixed_bit}")
        # 2026-11-30 审计(2.1): per_layer 车道会用自己的 cap(default/map) 再钳一次,
        # 实测 fixed=8 + bit_cap_default=4 时权重实际是 4bit —— 两个"钉死"机制打架,
        # 日志还说配置写的是 8。这种组合只能报错, 不能让它静默选一个。
        _pm_this = str((cfg.get("compression") or {}).get("bit_cap_mode", "off")
                       or "off").lower()
        if _pm_this == "per_layer":
            p.error("compression.fixed_bit_wt=%d 与 bit_cap_mode=per_layer 冲突: "
                    "逐层车道会把位宽再钳到 bit_cap_default/bit_cap_map, "
                    "实际不等于 %d bit。二选一: 要么删 fixed_bit_wt 用车道, "
                    "要么 bit_cap_mode=off 用全局固定。" % (fixed_bit, fixed_bit))
        PAPER_DEFAULTS["min_bit_wt"] = fixed_bit
        PAPER_DEFAULTS["max_bit_wt"] = fixed_bit
        PAPER_DEFAULTS["bit_reduction"] = 0

    # baseline 的覆盖项也可写进 yaml, 保证"纯 GETA"的关断配置有记录
    bo = cfg.get("baseline_override") or {}
    bo_applied = {}
    for k, v in bo.items():
        if k in BASELINE_OVERRIDE and v is not None:
            BASELINE_OVERRIDE[k] = v
            bo_applied[k] = v

    # logging 块 -> log_level / log_file
    lg = cfg.get("logging") or {}
    if lg.get("level"):
        defaults["log_level"] = lg["level"]
    if lg.get("file"):
        defaults["log_file"] = lg["file"]
    if defaults:
        p.set_defaults(**defaults)

    _log("CONFIG", f"配置文件 {cfg_path}")
    if defaults:
        _log("CONFIG", "训练项: " +
             ", ".join(f"{k}={v}" for k, v in sorted(defaults.items())))
    if applied:
        _log("CONFIG", "compression: " +
             ", ".join(f"{k}={v}" for k, v in sorted(applied.items())))
    if bo_applied:
        _log("CONFIG", "baseline_override: " +
             ", ".join(f"{k}={v}" for k, v in sorted(bo_applied.items())))

    # ---- 第3章蒸馏开关组 (distill 块)
    # 默认全关: 不写 distill 块时, 训练行为与纯第2章 DACO 完全一致。
    # 配置对象解析在此处完成, 非法组合在这里就报错(而不是等到 step 中途才炸)。
    global DISTILL_CFG
    raw_distill = cfg.get("distill")
    if raw_distill is not None:
        from only_train_once.distillation import config as _dcfg
        # 覆盖来源: yaml 的 distill_overrides 列表 + 命令行 --set-distill(可重复)
        # set_distill 是 --set-distill 的 yaml 写法，与 distill_overrides 等价
        yaml_overrides = (list(cfg.get("distill_overrides") or [])
                          + list(cfg.get("set_distill") or []))
        cli_overrides = _find_distill_overrides(sys.argv[1:])
        DISTILL_CFG = _dcfg.resolve(raw_distill)
        if yaml_overrides or cli_overrides:
            DISTILL_CFG = _dcfg.apply_overrides(
                DISTILL_CFG, yaml_overrides + cli_overrides)
            _log("DISTILL", f"覆盖: {yaml_overrides + cli_overrides}")
        for line in _dcfg.summary_lines(DISTILL_CFG):
            _log("DISTILL", line)

        # 2026-11-30 审计: 13 份 nodistill 控制臂把模板整块抄下来(子块 enabled=true)
        # 却把总开关关掉 -> 运行时不创建, 子块全不生效。显式提示, 避免配置读起来像开了。
        if not DISTILL_CFG.get("enabled"):
            _sub = [k for k in ("decision", "feature", "weight")
                    if DISTILL_CFG.get(k, {}).get("enabled")]
            if _sub:
                _log("DISTILL", f"[W-SUBOFF] distill.enabled=false, 但 {_sub} 子块 enabled=true: "
                                "整块不会挂载(运行时根本不创建), 这些开关不生效")
    else:
        DISTILL_CFG = None
        if _find_distill_overrides(sys.argv[1:]):
            p.error("传了 --set-distill 但配置里没有 distill 块, 覆盖无处可落")

    args = p.parse_args()
    args.config = cfg_path
    _FANIN["on"] = bool(getattr(args, "fanin_rescale", False))
    _FANIN["steps"] = int(getattr(args, "fanin_probe_steps", 5) or 5)
    _FANIN["max_scale"] = float(getattr(args, "fanin_max_scale", 2.0) or 2.0)
    return args


def main():
    p = argparse.ArgumentParser(
        description="通用训练入口: python train.py <config.yaml> "
                    "(配置全在 yaml, 命令行仅作临时覆盖)")
    p.add_argument("config", nargs="?", default=None,
                   help="YAML 配置文件, 如 configs/compare_resnet20.yaml; "
                        "命令行参数优先覆盖 yaml 中的同名项")
    # ---- 第3章蒸馏开关组的命令行覆盖 (与 yaml 的 distill_overrides 等价) ----
    p.add_argument("--set-distill", action="append", default=None,
                   dest="set_distill", metavar="PATH=VALUE",
                   help="覆盖 distill 配置, 可重复, 如 "
                        "--set-distill decision.severity=heavy "
                        "--set-distill feature.budget=uniform")
    p.add_argument("--model", default="resnet20", choices=sorted(MODEL_ZOO))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="auto=有卡就用卡; 接线 smoke 用 cpu, 避免与在跑的臂抢 GPU")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "imagenet"],
                   help="数据入口; imagenet 走 <data-dir>/train 与 <data-dir>/val 两个 ImageFolder")
    p.add_argument("--num-classes", type=int, default=0, dest="num_classes",
                   help="0 = 按 arch 查表 (cifar 10 / imagenet 1000)")
    p.add_argument("--img-size", type=int, default=0, dest="img_size",
                   help="0 = 按 arch 查表 (cifar 32 / imagenet 224)")
    p.add_argument("--train-subset", type=int, default=0, dest="train_subset",
                   help="只用前 N 张训练图 (等间隔抽样, 0=全量)")
    p.add_argument("--eval-subset", type=int, default=0, dest="eval_subset",
                   help="验证集抽 N 张 (等间隔抽样, 0=全量)")
    p.add_argument("--bn-immediate-recalib", action="store_true",
                   dest="bn_immediate_recalib",
                   help="commit(剪枝置零)当步立刻重估 BN(running stats), 而不是等 epoch 末; "
                        "默认关(与历史行为逐位一致)")
    p.add_argument("--bn-subset", type=int, default=2000, dest="bn_subset",
                   help="BN 重估最多用多少张训练图(仅 ImageNet 路径生效)")
    p.add_argument("--bn-recalib-bs", type=int, default=128, dest="bn_recalib_bs",
                   help="BN 重估 loader 的 batch size(默认 128; 配 300 batch 需 38400 张,"
                        " CIFAR 50000 张足够; 原来写死 256 只能 196 batch)")
    p.add_argument("--bn-eval-dual", action="store_true", dest="bn_eval_dual",
                   help="每期 eval 额外算一个 BN 重估读数(无增强 clean loader), 只进日志与"
                        " history[val_acc_bn], 读完立刻还原 BN 缓冲; 默认关(=历史行为)")
    p.add_argument("--bn-eval-dual-batches", type=int, default=200,
                   dest="bn_eval_dual_batches", help="dual 读数重估用的 batch 数(默认 200)")
    p.add_argument("--no-bn-recalib", action="store_true",
                   dest="no_bn_recalib",
                   help="关闭全部 BN 重估(commit 触发与 cooldown 触发), 只留 momentum 滑动; "
                        "用来对照这条路径值不值那 11% 时间")
    p.add_argument("--commit-lr-scale", type=float, default=1.0,
                   dest="commit_lr_scale",
                   help="commit(剪枝置零)之后的若干期内把 lr 乘上该系数; 1.0=关"
                        "(与历史逐位一致)。用于验证 commit 期跌幅 ∝ commit 期 lr")
    p.add_argument("--commit-lr-epochs", type=int, default=0,
                   dest="commit_lr_epochs",
                   help="commit 后 lr 压降持续的期数(0=关)")
    p.add_argument("--fanin-rescale", action="store_true", dest="fanin_rescale",
                   help="commit 后按 f_in 重标定 conv 存活输入权重(默认关); "
                        "探针只在开关打开时才注册 hook")
    p.add_argument("--fanin-probe-steps", type=int, default=5,
                   dest="fanin_probe_steps",
                   help="commit 后统计输入通道方差用的训练步数(默认 5, 越小越省但噪声大)")
    p.add_argument("--fanin-max-scale", type=float, default=2.0,
                   dest="fanin_max_scale",
                   help="单次重标定的缩放上限(默认 2.0)")
    p.add_argument("--epochs", type=int, default=85,
                   help="joint 训练 epochs (默认 85, 配合 warmup 15 = 100 总)")
    p.add_argument("--warmup-epochs", type=int, default=15)
    p.add_argument("--cooldown-epochs", type=int, default=0,
                   help="cooldown 阶段 epochs: 剪枝与位宽下降结束后只做 finetune "
                        "(默认 0; 需要复现 run_daco_cifar10 的 10+200+20 调度时设 20)")
    p.add_argument("--data-dir", default="datasets/cifar10")
    p.add_argument("--out", default="outputs/baseline_vs_daco")
    p.add_argument("--root", default=None,
                   help="框架根目录 (默认本仓库; 指向原版 worktree 即可做跨框架对比)")
    p.add_argument("--variant", default="adam", choices=["adam", "adamw", "sgd", "muon"],
                   help="优化器变体。必须用 adam: GETA 量化参数梯度量级 ~1e9, "
                        "sgd 会一步爆炸导致量化层 forward 退化")
    p.add_argument("--lr", type=float, default=1e-3, help="权重学习率 (adam 下 1e-3)")
    p.add_argument("--momentum", type=float, default=0.0,
                   help="SGD 一阶动量(标准 CIFAR 配方 0.9); adam 下忽略")
    p.add_argument("--lr-eta-min-ratio", type=float, default=0.01,
                   dest="lr_eta_min_ratio",
                   help="余弦退火终点 = lr * 该比例 (默认 0.01 -> 1e-5)。"
                        "写死 1.0 时起点=终点, 退火失效")
    p.add_argument("--quant-mode", default="weight_and_activation",
                   dest="quant_mode",
                   choices=["weight_and_activation", "weight_only", "none"],
                   help="量化模式: weight_and_activation | weight_only | none(纯 FP32, 只剪枝)")
    p.add_argument("--log-file", default=None, dest="log_file",
                   help="训练日志路径 (默认 {out}/train.log, 与终端同时输出)")
    p.add_argument("--log-level", default="info", dest="log_level",
                   choices=["debug", "info", "warn"],
                   help="底层 logger 级别; debug 会打出 MCSS 每层每 criterion 明细")
    # ---- 优化器细项 (yaml 的 optimizer 块) ----
    p.add_argument("--lr-quant", type=float, default=1e-3, dest="lr_quant",
                   help="量化参数学习率 (d_quant/q_m/t_quant)")
    p.add_argument("--weight-decay", type=float, default=1e-4, dest="weight_decay")
    p.add_argument("--importance-criteria", default="default",
                   dest="importance_criteria",
                   help="重要性打分标准; default 为 OTO 内置组合")
    p.add_argument("--projection-periods", type=int, default=1,
                   dest="projection_periods")
    p.add_argument("--projection-steps", type=int, default=1,
                   dest="projection_steps")
    p.add_argument("--pruning-steps", type=int, default=1, dest="pruning_steps")
    p.add_argument("--max-grad-norm", type=float, default=0.0, dest="max_grad_norm",
                   help="全局梯度范数裁剪; 0=关(默认)。0.4+8bit 线单期硬崩的兜底手段")
    p.add_argument("--log-grad-norm-every", type=int, default=0,
                   dest="log_grad_norm_every",
                   help="每 N 步打一行 [DACO][GRAD]; 0=不打。裁剪关闭时也会实测范数")
    # ---- 数据细项 (yaml 的 dataset 子块) ----
    p.add_argument("--norm-mean", type=float, nargs=3,
                   default=None, dest="norm_mean",
                   help="三通道均值; 不填则按 arch/dataset 预设 (cifar/imagenet)")
    p.add_argument("--norm-std", type=float, nargs=3,
                   default=None, dest="norm_std",
                   help="三通道标准差; 不填则按 arch/dataset 预设")
    p.add_argument("--crop-padding", type=int, default=4, dest="crop_padding",
                   help="RandomCrop 的 pad 像素; 0 表示不做裁剪增强")
    p.add_argument("--hflip", type=lambda s: str(s).lower() not in ("0", "false", "no"),
                   default=True, dest="hflip", help="是否随机水平翻转")
    p.add_argument("--eval-batch-size", type=int, default=256,
                   dest="eval_batch_size")
    # ---- 原型 ----
    p.add_argument("--prototypes-max-samples", type=int, default=2000,
                   dest="prototypes_max_samples",
                   help="每 epoch 提原型用的样本上限 (固定前 N 个, 保证跨 epoch 可比)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--amp", action="store_true",
                   help="warmup 段启用 fp16 autocast+GradScaler(主权重仍 fp32); "
                        "量化段自动关闭, 因为 q_m/d_quant 超出 fp16 动态范围")
    p.add_argument("--cudnn-benchmark", action="store_true", dest="cudnn_benchmark",
                   help="允许 cudnn 自动选 conv 算法(更快, 但同 seed 两次运行数值不可比)")
    # 233: Ampere(如 3070)上 PyTorch 默认 cudnn.allow_tf32=True —— conv 的乘加在
    # TF32(10 bit 尾数)里做, 相对误差 ~1e-3。它作用在每一个卷积、并进梯度,
    # 所以"4bit 前沿 -2.18pt"里有多少是量化、多少是 TF32, 必须实测分离。
    p.add_argument("--no-tf32", action="store_true", dest="no_tf32",
                   help="禁用 TF32(cudnn conv 与 matmul 走真 fp32; 慢一些, 数值更准)")
    p.add_argument("--quick-test", action="store_true",
                   help="1 epoch, 无 warmup (验证链路)")
    p.add_argument("--random-data", action="store_true",
                   help="用随机数据代替 CIFAR-10 (验证代码链路, 不需下载数据集)")
    p.add_argument("--legacy-data", action="store_true",
                   help="用旧的 PIL 逐张解码数据管道 (慢, 仅用于对照)")
    p.add_argument("--resume", action="store_true",
                   help="从 {out}/checkpoints/{model}_{mode}_latest.pt 断点续训")
    p.add_argument("--overwrite", action="store_true",
                   help="允许向已含 epoch 快照的 out 目录继续写(默认拒绝, 防两个实验互相覆盖)")
    p.add_argument("--strict-config", action="store_true", dest="strict_config",
                   help="配置里的未知键直接报错(默认只 WARN 后忽略): 键写了不生效时立刻停下")
    p.add_argument("--resume-from", default=None, dest="resume_from",
                   metavar="PATH",
                   help="从指定 ckpt 续训(优先于 --resume), 例如 warmup 结束的 "
                        "resnet20_daco_ep15.pt; 改代码后复用已完成的前段用这个")
    p.add_argument("--init-from", default=None, dest="init_from", metavar="PATH",
                   help="只灌权重、从 ep0 重开调度(用于拿热身权重起跑压缩+蒸馏); "
                        "与 --resume-from 不同, 不继承 epoch 计数/优化器/调度器")
    p.add_argument("--ckpt-every", type=int, default=10, dest="ckpt_every",
                   help="每 N 个 epoch 额外存一份快照 (0=只存 latest, 默认 10)")
    p.add_argument("--modes", default="baseline,daco")
    p.add_argument("--prune-shape", default="cosine",
                   choices=["linear", "cosine"], dest="prune_shape",
                   help="DACO 的剪枝预算形状 (baseline 恒为 linear 阶梯): "
                        "cosine=前多后少; linear=每 epoch 均摊。两者总和都 = target")
    p.add_argument("--prune-floor", type=float, default=0.0, dest="prune_floor",
                   help="cosine 形状的尾部下限 (0=末期几乎不剪, 0.2=末期仍保留 20%% 权重)")
    p.add_argument("--quant-calib-batches", type=int, default=8,
                   dest="quant_calib_batches",
                   help="激活量程标定用几个 batch(影响 q_m_act 初值; 默认 8)")
    p.add_argument("--prune-end-ratio", type=float, default=1.0,
                   dest="prune_end_ratio",
                   help="剪枝预算只投放到前 ratio 比例的期(1.0=旧行为), 其余期留恢复期")
    p.add_argument("--prune-layer-cap", type=float, default=0.0,
                   dest="prune_layer_cap",
                   help="每层已剪组比例上限(0=关); 防全局 topk 把深层整层判冗余")
    p.add_argument("--prune-size-bias", type=float, default=0.0,
                   dest="prune_size_bias",
                   help="通道尺寸偏置 beta(0=关): 重要度按元素数 e^-beta 折价, "
                        "宽通道在先被剪, 同 dead%% 下 elem0 更高")
    p.add_argument("--prune-budget", default="fixed", dest="prune_budget",
                   choices=["rcajs", "fixed"],
                   help="DACO 的剪枝组数由谁决定: fixed=预生成形状数组(推荐, 终点严格 0.5); "
                        "rcajs=RCAJS 绝对速率接管(注意: r_p 未按形状归一化, "
                        "ceil(0.08*448)=36 组/期会在第 7 个 epoch 就剪满 0.5)")
    args = _apply_config(p)

    # ---- 日志: 终端 + 文件双写, 并把本次配置落盘 ----
    log_path = args.log_file or os.path.join(args.out, "train.log")
    open_log(log_path)
    flush_pending()
    dump_run_config(args, os.path.join(args.out, "run_config.yaml"))

    # 抑制底层高频 INFO: MCSS 每层每 criterion 一行, 一次 pruning 就有上百行,
    # 会把真正的 epoch 日志冲掉。需要看细节时用 --log-level debug。
    lv = {"debug": logging.DEBUG, "info": logging.INFO,
          "warn": logging.WARNING}.get(args.log_level, logging.INFO)
    logging.getLogger().setLevel(lv)
    logging.getLogger("GETA").setLevel(lv)
    logging.getLogger("DACO.rcajs").setLevel(lv)
    logging.getLogger("DACO.importance_score").setLevel(
        logging.DEBUG if args.log_level == "debug" else logging.WARNING)

    _log("SYS", f"modes={args.modes} model={args.model} "
                f"epochs={args.epochs}+{args.warmup_epochs}w "
                f"out={os.path.abspath(args.out)}")
    _log("SYS", f"python={sys.executable} root={FRAMEWORK_ROOT} "
                f"log_level={args.log_level}")

    if args.quick_test:
        args.epochs = 1
        args.warmup_epochs = 0
        _log("SYS", "QUICK TEST: 1 epoch, no warmup")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    all_results = []
    failed = []
    for mode in modes:
        try:
            r = run_experiment(args, mode)
            save_result(r, args.out)
            all_results.append(r)
        except Exception as e:
            # 不要静默吞掉: 之前 baseline 构造期 KeyError 被这里吃掉,
            # 进程照样 exit 0, 结果只剩 daco 一个 mode 却没人发现。
            failed.append((mode, repr(e)))
            _log("ERROR", f"{mode}: {e}")
            traceback.print_exc()

    if failed:
        _log("SYS", "=" * 60)
        for mode, err in failed:
            _log("SYS", f"失败 mode: {mode} -> {err}")
        _log("SYS", f"成功 {len(all_results)}/{len(modes)} 个 mode, 退出码 1")
        _log("SYS", "=" * 60)
        close_log()
        raise SystemExit(1)

    if len(all_results) >= 2:
        _log("SYS", "=" * 60)
        _log("SYS", "对比汇总")
        b, d = all_results[0], all_results[-1]
        for k, label in [("best_val_acc", "Best Acc"), ("final_val_acc", "Final Acc"),
                         ("final_prune_ratio", "Sparsity"),
                         ("final_avg_weight_bit", "Avg W-bit"),
                         ("final_avg_act_bit", "Avg A-bit"),
                         ("final_cr_bops", "CR (BOPs)"),
                         ("final_overall_compress", "CR (legacy)")]:
            _log("SYS", f"{label:<14} baseline={b.get(k, 0):>10}  "
                        f"daco={d.get(k, 0):>10}")
        _log("SYS", "=" * 60)
    _log("SYS", f"输出目录 {os.path.abspath(args.out)}")
    _log("SYS", "出图(两个 mode 共用一个 out, 所以 origin-dir == ours-dir): "
                f"python plot_framework_compare.py "
                f"--origin-dir {args.out} --ours-dir {args.out} --out {args.out}")
    close_log()


if __name__ == "__main__":
    main()
