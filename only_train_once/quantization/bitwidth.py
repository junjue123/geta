"""位宽反推的唯一实现(2026-11-30 代码链路审计 2.6)。

背景: 全仓曾有 5 处各自手写 `round(log2(q_m^t / d_quant + 1) + 1)`。该公式在
q/d 不是"恰好整格"时系统性低估 1 bit:
    q/d = 4.49 -> 真实栅格 {0, +-d, +-2d, +-3d, +-4d} 共 9 个码 -> 需要 4 bit,
    而公式给 log2(5.49) + 1 = 3.46 -> 3。

实证(resnet20 4bit 臂 resnet20_daco_ep48.pt): 22 层权重有 19 层被低估,
均值 公式 3.14 vs 栅格 4.00; 同一份 ckpt 用公式算 CR_bops = 71.8x, 用栅格算
56.3x(DONE 行实际写 56.32x, 即 DONE 恰在舍入边界另一侧, 属巧合一致)。
d_quant 每步都在 GD 下漂移, 跨过舍入边界会让同一 epoch 的 [BITPER] 与 ckpt
复算差 1 bit -> 位宽读数不稳定。

统一口径: levels = 2 * round(q^t / d) + 1   (0 与两侧 +-1..+-N 个码)
          bits   = ceil(log2(levels))
该定义与 geta._d_quant_helper 的反解 d = q^t / (2^(bits-1) - 1) 互为逆。
"""
import math


def bit_width_from_qparams(q_m, d_quant, t_quant=None):
    """由量程 q_m 与步长 d_quant 反推位宽(整型, 至少 1)。"""
    q_abs = abs(float(q_m))
    d_abs = abs(float(d_quant))
    t = 1.0 if t_quant is None else float(t_quant)
    if not (math.isfinite(q_abs) and math.isfinite(d_abs) and math.isfinite(t)):
        raise ValueError("non-finite quant params")
    if q_abs < 1e-10 or d_abs < 1e-10:
        # 12-01: 整组被剪空(权重全 0)或步长塌到 0 时, 该组不承载任何可表示值 -> 0 比特。
        # 原实现此处 raise, 会在 ep32 这类"某层被剪死"的臂里把整个训练打断。
        return 0
    _exp = max(min(t * math.log(q_abs), 50.0), -50.0)
    levels_per_side = int(round(math.exp(_exp) / d_abs))
    levels = 2 * levels_per_side + 1
    if levels <= 2:
        return 1
    return int(math.ceil(math.log2(levels)))
