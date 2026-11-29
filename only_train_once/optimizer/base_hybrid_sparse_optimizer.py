from abc import ABC, abstractclassmethod

import numpy as np
import torch
from torch.optim.optimizer import Optimizer, required

from only_train_once.transform import (
    TensorTransform,
    index_transformation,
    index_transformation_param_group,
    tensor_transformation,
    tensor_transformation_param_group,
)

from .base_optimizer import BaseOptimizer
from .hyperparameter import DEFAULT_OPT_PARAMS, SUPPORT_GRADIENT_ESTIMATES
from .importance_score import calculate_importance_score, adjust_importance_criteria

# 日志开关: 关闭时在拼接/统计之前就跳过, 而不是靠 handler 层过滤
from only_train_once.utils.log_switches import on as _log_on


class SparseOptimizerMetrics:
    num_groups = 0
    num_zero_groups = 0
    num_important_groups = 0
    num_redundant_groups = 0

    # For CRIC
    num_violating_groups = 0
    num_trial_violating_groups = 0
    num_historical_violating_groups = 0

    norm_violating_groups = 0.0

    norm_params = 0.0
    norm_important_groups = 0.0
    norm_redundant_groups = 0.0

    group_sparsity = 0.0

    def __repr__(self) -> str:
        return "num_zero_grps: {num_zero_group}, gs: {group_sparsity:.2f}, norm_params: {norm_params:.2f}, norm_import: {norm_import:.2f}, norm_violating: {norm_violating:.2f}, norm_redund: {norm_redund:.2f}, num_grps_import: {num_grps_import}, num_grps_redund: {num_grps_redund}, num_grps_violating: {num_grps_violating}, num_grps_trial_violating: {num_grps_trial_violating}, num_grps_hist_violating: {num_grps_historical_violating}".format(
            num_zero_group=self.num_zero_groups,
            group_sparsity=self.group_sparsity,
            norm_params=self.norm_params,
            norm_import=self.norm_important_groups,
            norm_violating=self.norm_violating_groups,
            norm_redund=self.norm_redundant_groups,
            num_grps_import=self.num_important_groups,
            num_grps_redund=self.num_redundant_groups,
            num_grps_violating=self.num_violating_groups,
            num_grps_trial_violating=self.num_trial_violating_groups,
            num_grps_historical_violating=self.num_historical_violating_groups,
        )


class BaseHybridSparseOptimizer(BaseOptimizer):
    def __init__(
        self,
        params,
        variant="sgd",
        lr=required,
        first_momentum=None,
        second_momentum=None,
        dampening=None,
        weight_decay=None,
        target_group_sparsity=0.0,
        group_divisible=1,
        additional_defaults=dict(),
    ):
        if lr is not required and lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if variant not in SUPPORT_GRADIENT_ESTIMATES:
            raise ValueError(
                "Need to select a gradient estimation from {}".format(
                    SUPPORT_GRADIENT_ESTIMATES
                )
            )

        # Set up hyper-parameters related to baseline optimizer
        first_momentum = (
            first_momentum
            if first_momentum is not None
            else DEFAULT_OPT_PARAMS[variant]["first_momentum"]
        )
        second_momentum = (
            second_momentum
            if second_momentum is not None
            else DEFAULT_OPT_PARAMS[variant]["second_momentum"]
        )
        dampening = (
            dampening
            if dampening is not None
            else DEFAULT_OPT_PARAMS[variant]["dampening"]
        )
        weight_decay = (
            weight_decay
            if weight_decay is not None
            else DEFAULT_OPT_PARAMS[variant]["weight_decay"]
        )

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            first_momentum=first_momentum,
            second_momentum=second_momentum,
            dampening=dampening,
            variant=variant,
            grad_variant=dict(),
            global_start_idx=0,
            global_idx=0,
        )
        defaults.update(additional_defaults)

        super(BaseHybridSparseOptimizer, self).__init__(params, defaults)

        # Set up total number of prunable groups
        self.total_num_groups = 0
        for param_group in params:
            if param_group["is_prunable"] and not param_group["is_auxiliary"]:
                if param_group["num_groups"] <= group_divisible:
                    param_group["is_prunable"] = False
                else:
                    self.total_num_groups += param_group["num_groups"]

        self.group_divisible = group_divisible
        self.target_group_sparsity = target_group_sparsity
        self.target_num_redundant_groups = int(
            self.total_num_groups * min(self.target_group_sparsity, 0.999)
        )
        self.opt_metrics = SparseOptimizerMetrics()

        self.auxiliary_param_groups = dict()
        for group in self.param_groups:
            if group["is_auxiliary"]:
                self.auxiliary_param_groups[group["id"]] = group

    def gradient_descent_step(self, param_group):
        for p_name, p in zip(param_group["p_names"], param_group["params"]):
            if p_name not in param_group["grad_variant"]:
                continue
            if (
                param_group["weight_decay"] is not None
                and param_group["variant"] == "adamw"
            ):
                p.data.add_(
                    param_group["weight_decay"] * p.data, alpha=-param_group["lr"]
                )

            p.data.add_(param_group["grad_variant"][p_name], alpha=-param_group["lr"])

    def fix_pruned_groups_as_zeros(self, param_group):
        if len(param_group["pruned_idxes"]) > 0:
            for p, p_transform in zip(
                param_group["params"], param_group["p_transform"]
            ):
                pruned_idxes = index_transformation_param_group(
                    param_group["pruned_idxes"], p_transform, param_group
                )
                if p_transform == TensorTransform.NO_PRUNE:
                    continue
                else:
                    if (
                        p_transform == TensorTransform.TRANSPOSE
                        and len(p.data.shape) > 1
                    ):
                        p.data[:, pruned_idxes] = 0.0
                    else:
                        p.data[pruned_idxes] = 0.0

            # Tackle auxiliary params
            for ng_id, offset in param_group["auxiliary_ngs"]:
                pruned_aux_idxes = [i + offset for i in pruned_idxes]
                for aux_p in self.auxiliary_param_groups[ng_id]["params"]:
                    if aux_p.grad is None:
                        continue
                    aux_p.data[pruned_aux_idxes, ...] = 0.0

    def compute_importance_scores(self, **kwargs):
        global_start_idx = 0
        self.global_scores = list()  # Accumulate global scores
        # Calculate raw importance scores by varying criteria
        for group in self.param_groups:
            if group["is_prunable"] and not group["is_auxiliary"]:
                bit_layer = self.get_bitwidth_dict(group)
                self.bit_layers.update(bit_layer)
                # 修复: 传入 step 以激活 _record_and_plot 的跨实验清理逻辑,
                # 避免 CV 跨实验累积导致 stability_factor 错乱
                calculate_importance_score(
                    self.importance_score_criteria, group, self.bit_layers,
                    step=self.num_steps,
                )
                # [DACO-MCSS] 统一入口: 若优化器设置了 _mcss_smooth_factor 则调整分数
                # (由 run_daco_cifar10._apply_kappa_wiring 注入 kappa), 避免与 calculate_importance_score
                # 内部重复调用导致 smooth_factor 叠加失真。adjust 在 overall 聚合前执行。
                smooth = getattr(self, "_mcss_smooth_factor", None)
                if smooth is not None:
                    adjust_importance_criteria(
                        group, self.bit_layers,
                        history_window=getattr(self, "_mcss_history_window", 5),
                        smooth_factor=smooth,
                    )
                    # MCSS 生效性观测: adjust 内部 logger 是 DACO.importance_score,
                    # 没有 handler, 日志不落盘 -> 这里补一条确认它真的改了分数。
                    # 分档: debug 逐 group 明细; info 每 step 汇总一条(见循环后)。
                    _dbg = _log_on("mcss", "debug")
                    _k = list(group["importance_scores"].keys()) if _dbg else []
                    if _k:
                        _m = group["importance_scores"][_k[0]]
                        _mm = float(_m.float().mean().item()) if hasattr(_m, "float") else float(_m)
                        self.logger.info(
                            f"[DACO][MCSS] step={self.num_steps} smooth={smooth} "
                            f"W={getattr(self, '_mcss_history_window', 5)} "
                            f"n_crit={len(_k)} adj_mean={_mm:.4e}"
                        )
                    elif _log_on("mcss"):
                        _k2 = list(group["importance_scores"].keys())
                        if _k2:
                            _m2 = group["importance_scores"][_k2[0]]
                            _mm2 = (float(_m2.float().mean().item())
                                    if hasattr(_m2, "float") else float(_m2))
                            _acc = getattr(self, "_mcss_acc", None)
                            if _acc is None or _acc[0] != self.num_steps:
                                _acc = (self.num_steps, [])
                                self._mcss_acc = _acc
                            _acc[1].append(_mm2)

        # MCSS info 档: 每个 step 汇总一条(debug 档已逐 group 打过, 不重复)
        if _log_on("mcss") and not _log_on("mcss", "debug"):
            _acc = getattr(self, "_mcss_acc", None)
            if _acc and _acc[0] == self.num_steps and _acc[1]:
                _a = _acc[1]
                self.logger.info(
                    f"[DACO][MCSS] step={self.num_steps} "
                    f"smooth={getattr(self, '_mcss_smooth_factor', 0)} "
                    f"W={getattr(self, '_mcss_history_window', 5)} "
                    f"groups={len(_a)} adj_mean={sum(_a) / len(_a):.4e} "
                    f"adj_min={min(_a):.4e} adj_max={max(_a):.4e}"
                )
                self._mcss_acc = (_acc[0], [])

        # Normalize importance_score
        #   global (默认, 原版口径): 全模型所有层共用一个 Frobenius 范数。
        #   layer : 每层各自归一。目的见 docs/METHOD_CHANGES_SCORE_KL.md——
        #           全局范数下"某层分数整体偏小"会让该层所有组在全局 top-K 里垫底,
        #           表现为层内剪枝比例 12%~59% 的悬殊差异, 而该差异来自分数幅度
        #           (受参数量/初始化影响), 与"冗余度"无关。
        _norm_mode = str(getattr(self, "score_norm", "global") or "global").lower()
        normalization_denoms = dict.fromkeys(
            self.importance_score_criteria.keys(), self.safe_guard
        )
        _layer_denoms = {}   # id(group) -> {proxy: denom}; 不写进 group, 避免污染 state_dict
        if _norm_mode == "layer":
            for group in self.param_groups:
                if group["is_prunable"] and not group["is_auxiliary"]:
                    _d = dict.fromkeys(self.importance_score_criteria.keys(), self.safe_guard)
                    for proxy_name in self.importance_score_criteria:
                        if not proxy_name in group["importance_scores"]:
                            continue
                        _d[proxy_name] += torch.sum(
                            group["importance_scores"][proxy_name] ** 2, dim=0
                        ).item()
                    _layer_denoms[id(group)] = {
                        k: float(np.sqrt(v) + self.safe_guard) for k, v in _d.items()
                    }
        else:
            for group in self.param_groups:
                if group["is_prunable"] and not group["is_auxiliary"]:
                    for proxy_name in self.importance_score_criteria:
                        if not proxy_name in group["importance_scores"]:
                            continue
                        normalization_denoms[proxy_name] += torch.sum(
                            group["importance_scores"][proxy_name] ** 2, dim=0
                        ).item()
            for proxy_name in normalization_denoms:
                normalization_denoms[proxy_name] = (
                    float(np.sqrt(normalization_denoms[proxy_name])) + self.safe_guard
                )

        global_start_idx = 0
        for group in self.param_groups:
            if group["is_prunable"] and not group["is_auxiliary"]:
                group["importance_scores"]["overall"] = None
                for proxy_name in self.importance_score_criteria:
                    if not proxy_name in group["importance_scores"]:
                        continue
                    _den = (normalization_denoms[proxy_name]
                            if _norm_mode != "layer"
                            else _layer_denoms[id(group)][proxy_name])
                    group["importance_scores"][proxy_name].mul_(
                        self.importance_score_criteria[proxy_name] / _den
                    )
                    if group["importance_scores"]["overall"] is None:
                        group["importance_scores"]["overall"] = group[
                            "importance_scores"
                        ][proxy_name].clone()
                    else:
                        group["importance_scores"]["overall"] += group[
                            "importance_scores"
                        ][proxy_name]
                group["global_start_idx"] = global_start_idx
                group["global_idxes"] = np.arange(
                    global_start_idx, global_start_idx + group["num_groups"]
                )
                global_start_idx += group["num_groups"]
                self.global_scores.append(group["importance_scores"]["overall"])
        num_count = 0
        for group in self.param_groups:
            if group["is_prunable"] and not group["is_auxiliary"]:
                num_count += 1

    def compute_metrics(self):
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
                '''
                param_transform = None
                if p_transform == TensorTransform.MULTIHEAD_HEADDIM:
                    param_transform = tensor_transformation(param.data, p_transform, group['num_groups'], group['num_heads'])
                elif isinstance(p_transform, list):
                    param_transform = param.data.clone()
                    for (p_transform_type, p_transform_config) in p_transform:
                        if p_transform_type == TensorTransform.MULTIHEAD_HEADDIM:
                            head_dim = p_transform_config['head_dim']
                            num_heads = p_transform_config['num_heads']
                            param_transform = tensor_transformation(param_transform, p_transform_type, num_groups=head_dim, num_heads=num_heads)
                        elif p_transform_type == TensorTransform.MULTIHEAD_NUMHEAD or p_transform_type == TensorTransform.MULTIHEAD_NUMHEAD_SPREAD:
                            num_heads = p_transform_config['num_heads']
                            param_transform = tensor_transformation(param_transform, p_transform_type, num_heads)
                else:
                    param_transform = tensor_transformation(param.data, p_transform, group['num_groups'])
                '''
                param_transform = tensor_transformation_param_group(param.data, p_transform, group)
                if norm_group == None:
                    norm_group = torch.norm(param_transform, dim=1) ** 2
                else:
                    norm_group += torch.norm(param_transform, dim=1) ** 2
                # if p_transform == TensorTransform.NO_PRUNE:
                #     continue
                # param_transform = None
                # if p_transform == TensorTransform.MULTIHEAD_HEADDIM:
                #     param_transform = tensor_transformation_param_group(
                #         param.data, p_transform, group["num_groups"], group["num_heads"]
                #     )
                # else:
                #     param_transform = tensor_transformation_param_group(
                #         param.data, p_transform, group["num_groups"]
                #     )
                # if norm_group == None:
                #     norm_group = torch.norm(param_transform, dim=1) ** 2
                # else:
                #     norm_group += torch.norm(param_transform, dim=1) ** 2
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

    def state_dict(self):
        """
        Return a state_dict of the optimizer for restore.
        """
        state_dict = super().state_dict()

        state_dict["group_divisible"] = self.group_divisible
        state_dict["target_group_sparsity"] = self.target_group_sparsity
        state_dict["total_num_groups"] = self.total_num_groups
        state_dict["target_num_redundant_groups"] = self.target_num_redundant_groups

        return state_dict

    def load_state_dict(self, state_dict):
        import copy

        for attr_name in state_dict:
            if attr_name != "param_groups":
                setattr(self, attr_name, state_dict[attr_name])
            else:
                prev_param_groups = state_dict[attr_name]
                for param_group in self.param_groups:
                    prev_param_group = next(
                        (
                            _g
                            for _g in prev_param_groups
                            if param_group["id"] == _g["id"]
                        ),
                        None,
                    )
                    if prev_param_group is None:
                        raise Warning(
                            f"Param group {param_group['id']} does not find in previous state_dict."
                        )
                        continue
                    for param_group_attr_name in prev_param_group:
                        if param_group_attr_name == "params":
                            # Params need in-place inheritance.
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
                                    print(
                                        f"\tParam {p_name} does not find in previous state_dict."
                                    )
                        else:
                            param_group[param_group_attr_name] = copy.deepcopy(
                                prev_param_group[param_group_attr_name]
                            )

        self.auxiliary_param_groups = dict()
        for group in self.param_groups:
            if group["is_auxiliary"]:
                self.auxiliary_param_groups[group["id"]] = group

        del state_dict
