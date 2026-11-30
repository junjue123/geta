import logging
import math
from typing import Dict, Union

import torch
import torch.nn as nn

from .quant_layers import LAYER_TO_QUANTLAYER, QuantizeMixin, QuantizationMode, QuantizationType
from only_train_once.quantization.bitwidth import bit_width_from_qparams

"""
The model_to_quantize_model supports
    - both weight and activation quantization
    - both linear quantization (no t) and nonlinear quantization (yes t)

注意激活量程: initialize_quant_layer 只从权重推 q_m/d_quant, 对
quant_mode=WEIGHT_AND_ACTIVATION 会把"权重 max"当激活量程用(二者常差 1~2 个数量级),
于是激活在 SymQuantizerLinear.forward 里被大面积饱和 —— resnet20 实测仅量化
(零剪枝) val_acc 89.67% -> 10.00%, 10000 张测试图全判成同一类。
转换后必须调用 calibrate_activation_quant(或给 model_to_quantize_model 传 calib_loader)
用真实前向把 q_m_act / d_quant_act 重设到激活尺度。
"""


def _act_quant_layers(model: nn.Module):
    """取出所有做了激活量化的 QuantizeMixin 模块。"""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, QuantizeMixin)
            and m.quant_mode == QuantizationMode.WEIGHT_AND_ACTIVATION]


@torch.no_grad()
def calibrate_activation_quant(
    model: nn.Module,
    data_iter,
    num_batches: int = 8,
    num_bits: int = 16,
    logger=None,
    clip_ratio: float = 1.0,
    clip_ratio_map: Dict[str, float] = None,
) -> Dict[str, Dict[str, float]]:
    """用真实前向重设激活量程(q_m_act / d_quant_act)。

    做法: 先临时把激活量化关掉(quant_mode -> WEIGHT_ONLY), 让前向跑 FP32 激活,
    用 pre-hook 记下每层输入的 |x| 最大值, 再按 d = qmax / (2^(bits-1) - 1) 重设参数。
    量程与激活同尺度后不再有饱和; 位宽由 d/qmax 反算, 与 num_bits 一致。

    Args:
        model: 已转换过的量化模型
        data_iter: 产出 (x, y) 或 x 的可迭代对象(张量在内部搬到模型所在设备)
        num_batches: 校准用几个 batch
        num_bits: 激活量化位宽(要与转换时的 num_bits 一致)
        clip_ratio: 激活量程 = clip_ratio * 观测 absmax。4bit 下 absmax 会被长尾撑大
            (实测 per-layer MSE 最优只有 0.41*absmax), 权重与激活的上限口径应当
            各自独立 —— 权重走 per-channel absmax, 激活走这个 ratio。1.0 = 旧行为。
        logger: 可选 logging.Logger

    Returns:
        {层名: {"act_absmax": ..., "q_m_act": ..., "d_quant_act": ...}}
    """
    layers = _act_quant_layers(model)
    if not layers:
        return {}

    dev = next(model.parameters()).device
    # 转换会把层换成新构造的模块, 器件可能不一致; 校准是纯前向, 先统一到同一设备
    model.to(dev)
    ranges = {}
    saved_mode = {}
    handles = []

    def _mk(name):
        def hook(_module, inputs):
            if not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x) or x.numel() == 0:
                return
            v = float(x.detach().abs().max())
            if v > ranges.get(name, 0.0):
                ranges[name] = v
        return hook

    for name, m in layers:
        saved_mode[name] = m.quant_mode
        m.quant_mode = QuantizationMode.WEIGHT_ONLY   # 校准期用 FP32 激活
        handles.append(m.register_forward_pre_hook(_mk(name)))

    was_training = model.training
    model.eval()
    seen = 0
    try:
        for batch in data_iter:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            model(x.to(dev, non_blocking=True))
            seen += 1
            if seen >= num_batches:
                break
    finally:
        for h in handles:
            h.remove()
        for name, m in layers:
            m.quant_mode = saved_mode[name]
        model.train(was_training)

    denom = float(2 ** (num_bits - 1) - 1)
    out = {}
    for name, m in layers:
        _ratio = float(clip_ratio)
        if clip_ratio_map:
            _ratio = float(clip_ratio_map.get(name, _ratio))
        qmax = ranges.get(name, 0.0) * _ratio
        if qmax <= 0.0:
            continue
        m.q_m_act.data.fill_(qmax)
        m.d_quant_act.data.fill_(qmax / denom)
        out[name] = {"act_absmax": ranges.get(name, 0.0), "q_m_act": qmax,
                     "d_quant_act": qmax / denom, "clip_ratio": _ratio}

    if logger is not None:
        if out:
            vals = sorted(out.items(), key=lambda kv: kv[1]["act_absmax"])
            logger.info(
                "激活量程校准: %d/%d 层, act_absmax in [%.4f(%s), %.4f(%s)], %d batch",
                len(out), len(layers), vals[0][1]["act_absmax"], vals[0][0],
                vals[-1][1]["act_absmax"], vals[-1][0], seen)
        else:
            logger.warning("激活量程校准失败: 没有采到任何激活幅度")
    return out


def model_to_quantize_model(
    model: nn.Module,
    d_quant_init: float = 1e-4,
    t_quant_init: float = 1.0,
    q_m_init: float = 1.0,
    quant_init_by_module: bool = True,
    num_bits: int = 16,
    quant_type: Union[QuantizationType, str] = QuantizationType.SYMMETRIC_NONLINEAR,
    quant_mode: Union[QuantizationMode, str] = QuantizationMode.WEIGHT_ONLY,
    calib_loader=None,
    calib_batches: int = 8,
    act_clip_ratio: float = 1.0,
    act_clip_ratio_map: Dict[str, float] = None,
) -> nn.Module:
    """Convert model layers to quantized versions.

    Args:
        model: PyTorch model to convert
        d_quant_init: Initial quantization step size
        t_quant_init: Initial nonlinearity parameter
        q_m_init: Initial quantization range
        quant_init_by_module: Whether to initialize quantization parameters from module weights
        num_bits: Number of bits for quantization
        quant_type: Type of quantization (linear or nonlinear)
        quant_mode: Mode of quantization (weight-only or weight+activation)
        calib_loader: 可选; 给了就用真实前向校准激活量程(W+A 下强烈建议传)
        calib_batches: 校准用 batch 数

    Returns:
        Modified model with quantized layers.
    """

    def _get_submodules(model, key):
        parent_module = model.get_submodule(".".join(key.split(".")[:-1]))
        target_name_in_parent_module = key.split(".")[-1]
        target_module = model.get_submodule(key)
        return parent_module, target_module, target_name_in_parent_module

    logger = logging.getLogger(__name__)
    if isinstance(quant_type, str):
        try:
            quant_type = QuantizationType(quant_type)
        except ValueError:
            raise ValueError(
                f"Invalid quantization type: {quant_type}. Must be one of {[t.value for t in QuantizationType]}"
            )

    if isinstance(quant_mode, str):
        try:
            quant_mode = QuantizationMode(quant_mode)
        except ValueError:
            raise ValueError(
                f"Invalid quantization mode: {quant_mode}. Must be one of {[m.value for m in QuantizationMode]}"
            )

    converted_layers = 0
    for name, module in model.named_modules():
        if type(module).__name__ in LAYER_TO_QUANTLAYER:
            parent_module, target_module, target_name = _get_submodules(model, name)
            quant_module = LAYER_TO_QUANTLAYER[type(module).__name__].from_module(
                module=target_module,
                d_quant_init=d_quant_init,
                t_quant_init=t_quant_init,
                q_m_init=q_m_init,
                quant_type=quant_type,
                quant_mode=quant_mode,
                quant_init_by_module=quant_init_by_module,
                num_bits=num_bits,
            )
            setattr(parent_module, target_name, quant_module)
            converted_layers += 1

    logger.info(f"Converted {converted_layers} layers to quantized versions")
    if quant_mode == QuantizationMode.WEIGHT_AND_ACTIVATION:
        if calib_loader is not None:
            calibrate_activation_quant(model, calib_loader, num_batches=calib_batches,
                                       num_bits=num_bits, logger=logger,
                                       clip_ratio=act_clip_ratio,
                                       clip_ratio_map=act_clip_ratio_map)
        else:
            logger.warning(
                "激活量化未校准: q_m_act 仍是按权重 max 初始化的, 激活会被大面积饱和 "
                "(实测可把 val_acc 从 0.90 压到 0.10); 建议传 calib_loader, 或在转换后手动 "
                "调用 calibrate_activation_quant")
    return model


def get_quant_param_dict(model: nn.Module) -> Dict[str, Dict[str, float]]:
    """Extract quantization parameters from a model.

    Args:
        model: PyTorch model with quantized layers
    Returns:
        Dictionary mapping layer names to their quantization parameters
    """
    param_dict = {}
    for name, param in model.named_parameters():
        if any(qtype in name for qtype in ["d_quant", "t_quant", "q_m"]):
            layer_name = ".".join(name.split(".")[:-1])
            param_name = name.split(".")[-1]
            if layer_name not in param_dict:
                param_dict[layer_name] = {}
            param_dict[layer_name][param_name] = param.item()
    return param_dict


def get_bitwidth_dict(
    param_dict: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Calculate bitwidths for weights and activations of each layer.

    Args:
        param_dict: Dictionary mapping layer names to their quantization parameters

    Returns:
        Dictionary mapping layer names to their calculated bitwidths for weights and activations
    """
    bit_dict: Dict[str, Dict[str, float]] = {}

    def _calculate_bitwidth(d_quant: float, q_m: float, t_quant: float = 1.0) -> float:
        return float(bit_width_from_qparams(q_m, d_quant, t_quant))

    for key, params in param_dict.items():
        bit_dict[key] = {}
        # weight bitwidths
        d_quant_wt = params["d_quant_wt"]
        q_m_wt = abs(params["q_m_wt"])
        t_quant_wt = params.get("t_quant_wt", 1.0)
        bit_width_wt = _calculate_bitwidth(d_quant_wt, q_m_wt, t_quant_wt)
        bit_dict[key]["weight"] = bit_width_wt
        # activation bitwidths
        if "d_quant_act" in params:
            d_quant_act = params["d_quant_act"]
            q_m_act = abs(params["q_m_act"])
            t_quant_act = params.get("t_quant_act", 1.0)
            bit_width_act = _calculate_bitwidth(d_quant_act, q_m_act, t_quant_act)
            bit_dict[key]["activation"] = bit_width_act

    return bit_dict
