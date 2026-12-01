# -*- coding: utf-8 -*-
"""日志开关注册表。

目的：把 DACO 各子系统的诊断日志收进一组显式开关，默认只输出"每期关键量"，
需要分析中间量时再打开，避免每次分析都去翻几十万行日志。

用法（调用点侧，零成本短路）：

    from only_train_once.utils.log_switches import on
    if on("gamma"):
        self.logger.info(f"[DACO][GAMMA] ...")

`on()` 只做一次字典查找，关闭时不会进入 f-string 拼接，因此逐 step 的探针
（[DECAY] / [GAMMA]）关掉后不产生字符串开销。

开关来源优先级：
1. config 的 `debug.log`（或 `debug.log_switches`）段里显式写的值；
2. 环境变量 GETA_LOG_<NAME>（1/0）；
3. 默认档位（见 DEFAULTS）。
"""

import os

# 分两档: "info" 每期一次的关键量; "debug" 逐步中间量(逐 step 探针)
DEFAULTS = {
    # 每期关键量, 默认开
    "gamma":      "info",     # [DACO][GAMMA] 冗余/存活幅度比
    "rcajs":      "info",     # [DACO][RCAJS] 每期 rate/adaptive/Δ_p/Ψ
    "prune":      "info",     # [DACO][PRUNE] 每期剪了多少
    "bit":        "info",     # [BIT] 位宽下台阶
    "bitdist":    "info",     # [DACO][BITDIST] 位宽分布
    "phi":        "info",     # [PHI] φ 门控
    "mcss":       "info",     # [DACO][MCSS] 分数修正摘要
    "bn":         "info",     # [BN] BN 重估
    "lrdn":       "info",     # [LRDN] commit 期 lr 压降
    "distill":    "info",     # [DISTILL] 蒸馏体检
    "dacf":       "info",     # [DISTILL] 里 w_viol/w_dev_* 那一段
    "diffusion":  "info",     # [DACO][DIFFUSION] 每期一次的 DGD 噪声摘要(每期一条, 不是逐步)
    # 逐步中间量, 默认关
    "decay":      "off",      # [DACO][DECAY] 每 20 步 pre/post_decay/post_gd
    "grad":       "info",     # 每期一条 grad_norm mean/max 摘要; 逐步需 log_grad_norm_every>0
    "quant_step": "off",      # d_quant 每步值
    "eps":        "off",      # ε-球逐步进度
    "teacher":    "off",      # 教师取样逐样本细节
    "bitcap":     "info",     # [DACO][BITCAP] 每期每层位宽上限收紧摘要
    "qparam":     "off",      # [QPARAM] 每期 q_m_wt/q_m_act/d_quant 跨层均值与漂移
}


_LEVELS = {"off": 0, "info": 1, "debug": 2}
_CACHE = dict(DEFAULTS)

# 逐 step 探针的输出频率(每 N 步一条), 可由 config 的 debug.log_every 覆盖
_FREQ_DEFAULTS = {
    "gamma": 390,             # [DACO][GAMMA] 每期一条(1 期 390~400 步); 要逐步细节写 debug.log_every
    "decay": 20,              # [DACO][DECAY] 每 20 步一条
}
_FREQ = dict(_FREQ_DEFAULTS)


def setup(cfg_debug=None):
    """从 config 的 debug 段读开关。接受 {"log": {...}} 或 {"log_switches": {...}}。"""
    if not isinstance(cfg_debug, dict):
        return
    table = cfg_debug.get("log") or cfg_debug.get("log_switches") or {}
    if not isinstance(table, dict):
        return
    for k, v in table.items():
        key = str(k).lower()
        if key in _CACHE and str(v).lower() in _LEVELS:
            _CACHE[key] = str(v).lower()
    # 频率: debug.log_every 段, 例 {gamma: 100, decay: 20}
    freq = cfg_debug.get("log_every") or {}
    if isinstance(freq, dict):
        for k, v in freq.items():
            key = str(k).lower()
            try:
                iv = int(v)
            except Exception:
                continue
            if key in _FREQ and iv >= 0:
                _FREQ[key] = iv


def on(name, level="info"):
    """name 的档位是否达到 level（缓存字典查找，无字符串拼接开销）。"""
    want = _LEVELS.get(level, 1)
    return _LEVELS.get(_CACHE.get(name, "off"), 0) >= want


def every(name, default=100):
    """探针输出频率(每 N 步一条)。优先级: GETA_<NAME>_LOG_EVERY 环境变量 >
    config 的 debug.log_every > 内置默认。零取舍成本, 只在探针真要输出时调一次。"""
    key = str(name).lower()
    env = os.environ.get("GETA_" + key.upper() + "_LOG_EVERY")
    if env:
        try:
            return int(env)
        except Exception:
            pass
    return int(_FREQ.get(key, default))


def off_all():
    for k in _CACHE:
        _CACHE[k] = "off"


def current():
    return dict(_CACHE)


def current_freq():
    return dict(_FREQ)


def _from_env():
    for k in list(_CACHE):
        v = os.environ.get("GETA_LOG_" + k.upper())
        if v and v.lower() in _LEVELS:
            _CACHE[k] = v.lower()


_from_env()


# ---------------------------------------------------------------------------
# 日志记录过滤器: 按 [DACO][TAG] 前缀把开关关闭的子系统日志挡住
# ---------------------------------------------------------------------------
import logging as _logging
import re as _re

_TAG_MAP = {
    "GAMMA": "gamma", "RCAJS": "rcajs", "PRUNE": "prune", "BIT": "bit",
    "BITDIST": "bitdist", "PHI": "phi", "MCSS": "mcss", "BN": "bn", "LRDN": "lrdn",
    "DISTILL": "distill", "DACF": "dacf", "DECAY": "decay",
    "DIFFUSION": "diffusion", "PROJ": "bit", "PHASE": "prune",
}
_TAG_RE = _re.compile(r"\[DACO\]\[([A-Z_]+)\]")


class SwitchFilter(_logging.Filter):
    """开关为 off 的 [DACO][TAG] 记录不落盘; 非 DACO 日志一律放行。"""

    def filter(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if "[DACO][" not in msg:
            return True
        m = _TAG_RE.search(msg)
        if not m:
            return True
        name = _TAG_MAP.get(m.group(1))
        if name is None:
            return True
        return on(name)


def install_filter(name=None):
    """把 SwitchFilter 装到指定 logger(默认 root)的所有 handler 上, 幂等。"""
    lg = _logging.getLogger() if name is None else _logging.getLogger(name)
    for h in lg.handlers:
        if not any(isinstance(f, SwitchFilter) for f in h.filters):
            h.addFilter(SwitchFilter())


def install_all():
    """root 与所有已存在的具名 logger 都装一遍(幂等到 handler 级)。"""
    install_filter()
    for nm in list(_logging.Logger.manager.loggerDict.keys()):
        try:
            install_filter(nm)
        except Exception:
            continue
