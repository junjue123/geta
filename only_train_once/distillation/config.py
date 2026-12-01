#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第3章蒸馏的 YAML 开关组: schema / 校验 / 覆盖 / 生效摘要。

设计原则
--------
1) **默认全关**。不加 distill 块时, 训练行为与现在完全一致(纯第2章 DACO)。
2) **一个总开关 + 三个机制开关 + 两个教师开关**, 每个都能独立关;
   关掉某个开关要能让其它部分仍然合法(便于做"缺失对照"而不改代码)。
3) **参数全在 yaml 里**, 代码里不出现魔法数。改超参不改代码。
4) 未知键直接报错(而不是静默忽略): 拼错键名是这类配置最常见的坑,
   `teacher.hist.max_cnt` 写错会被静默丢弃, 然后你以为在跑 2 个教师其实跑了 1 个。

开关层级
--------
distill
├── enabled                  总开关
├── teacher
│   ├── hist.enabled         T_hist(可靠教师, 做软标签/特征锚/ref)
│   └── cf.enabled           T_cf(反事实教师, 只做逐视图密集奖励)
├── decision.enabled         决策层: 视图组 + reward + GRPO + ref KL
├── feature.enabled          表征层: 中间层特征 KL(走梯度注入)
├── weight.enabled           参数层: post-step ε-球投影
└── diagnostics.effective_rank.enabled    I5 停止准则(只读, 不改训练)
"""

import copy
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ===========================================================================
# 默认值(全部为"关闭/最保守"取值)
# ===========================================================================
DISTILL_DEFAULTS = {
    "enabled": False,

    # ---------------- 教师集合 ----------------
    "teacher": {
        "source": "trajectory",          # trajectory | none
        "hist": {                        # 可靠教师: 压缩更少 + acc 达标
            "enabled": False,
            "max_count": 2,
            "require_warmup_mid": True,  # 必须含热身中段快照(IB 论断的可证伪点)
            "extra_source_mode": None,   # 附加教师的 ckpt 前缀 mode
            "extra_source_dir": None,    # 附加教师目录(跨 run)
            "extra_source_epochs": [],   # 从该目录直接指名的 epoch(多教师投票)
            # 多目录附加教师: [{"dir": "outputs/xxx", "mode": "daco", "epochs": [2, 10]}, ...]
            # 教师池要跨多个 output 取快照时用(单值键只够挂一个目录)。与上面三个
            # 标量键可并存, 依次追加; ep 号全局唯一, 重号跳过。
            "extra_sources": [],
            "coordinate": "compression", # compression | epoch_even
            "pick": "earliest",          # earliest | mid | end (E4 的 K=1 取样口径)
            "dynamic": False,            # True: 每期刷新 dense/nearest/random 三教师
            "dense_epoch": 50,           # dynamic 模式下的热身末 dense 教师
            "nearest_window": 3,         # nearest 只从最近 N 个 epoch 里取
            "random_window": 20,         # random 只从最近 N 个历史 epoch 里取
            "random_seed": 1,            # random 采样种子(按 epoch 派生, 可复现)
            "source_dir": "",            # 空 = 本次 run 的 out; 可指向别的实验目录
            "source_mode": "",           # 空 = 本次 mode; 跨目录时要写(resnet20_baseline_ep* 等)
            "admit_acc_delta": 0.02,     # acc >= acc(theta_t) - delta 才准入
            # 教师 ckpt 载入后是否重估 BN running stats(默认开)。
            # 压缩中途快照的 BN 统计量停留在"上次前向"的值, 直接 eval 会低估精度:
            # 主链 ep22 日志 val 0.8844, 直接 quick_acc 只有 0.8029 -> 被准入判据
            # 当弱教师拒掉, 教师池永远凑不出第二个。关掉等于回到旧行为。
            "bn_recalib": True,
            # dynamic 扫描目录: 空 = 本次 run 的 out。指向别的实验目录可复现
            # "同权重 + 同一批教师"的对照(教师集是崩溃归因里唯一可控制的输入)。
            "hist_dir": "",
            # 显式钉死 dynamic 教师 epoch(留空 = 按 nearest/random 规则抽)。
            # 用途: 把"某个教师快照是否致命"从抽签里摘出来做单变量判据。
            "force_epochs": [],
            # 动态路径(dynamic=true)此前根本不走准入分支, 阈值形同虚设:
            # cosine 臂 ep56(val 0.74) 靠 CKA 0.977 拿了 43.6% 权重。
            # admit_dynamic=True 才在 refresh() 里逐期按精度过滤(默认关, 历史语义不变),
            # 且随机位是"先在合格集合里过滤、再随机抽", 不是先抽再否决。
            "admit_dynamic": False,
            "admit_acc_batches": 10,     # 准入评精度只跑前 N 个 batch(约 0.4% 误差)
            # 随机位准入判据(多态): 0 = 关(退回 admit_acc_delta 绝对口径),
            # 0 < v <= 1 -> 相对门槛 教师 acc >= v * 学生 acc (0.95 = 教师不得低于学生的 95%),
            # v > 1     -> 个数模式, 取精度最高的前 int(v) 个候选再随机。
            "admit_value": 0.0,
            # F7: step 级 EMA 教师, 顶替 nearest 位。nearest 是上一期的静态快照,
            # 期内 390 step 完全不动 -> 教师滞后; EMA 每 every_steps 步跟一次,
            # commit(每期开始)时重置为当前学生, 跨期不继承漂移。
            "ema": {"enabled": False, "decay": 0.99, "every_steps": 10},
            # U2 方向门(默认关): 教师给的软标签方向与监督方向是否一致。
            # 精度准入只回答"它自己强不强", 不回答"它把学生往哪儿拽"; cosine 臂里
            # ep56(val 0.74) 靠 CKA 拿到 43.6% 权重, 就是"强/相似但方向不对"的典型。
            # tau=0 表示只剔负相关; 固定选教师(force_epochs)同样走这条门。
            "dir_gate": {"enabled": False, "tau": 0.0, "batches": 2, "temp": 4.0},
        },
        "cf": {                          # 反事实教师: 更宽松压缩配置套在当前权重
            "enabled": False,
            "implement": "shadow",       # shadow | none(只留 T_hist)
        },
    },

    # ---------------- 决策层 ----------------
    "decision": {
        "enabled": False,
        # 决策层降频: 1 = 每步都跑(历史口径, 默认不变)。>1 时只在每 N 步跑一次
        # G 视图前向+reward, 其余步直接跳过本项(返回 None,{}), 与 feature.every_steps
        # 同一语义。实测 CIFAR joint 的 extra 84 + bwd 100 里, G=8 视图占七成以上,
        # 降到 1/4 约省 60~70ms/step; ImageNet B16 约省 160ms/step。
        "every_steps": 1,
        # pg(策略梯度, 历史口径) | soft_distill(软目标一致性蒸馏)
        # soft_distill 不依赖 reward/advantage: 教师=干净视图分布(detach),
        # 学生=各增强视图, loss=T^2*mean KL。KL 恒有梯度 -> 没有"全错组无梯度",
        # 温度平滑 -> 不推高置信度。七臂实测二值 reward 的任何形态都会崩,
        # 且伤害在期内均匀分布(不是集中在期初), 所以改目标而不改时机。
        "mode": "pg",
        # group_mode: 组内成员是谁 —— GRPO 的"组"决定了优势的含义。
        #   augment(历史口径): 成员 = 同一图像的 G 个增强视图, 优势只能刻画"表征一致性"
        #     (同一组权重在不同视图上的对错差异), 与"样本值不值得学"无关。
        #   teacher: 成员 = 教师池里的各教师(≥2)对**干净**样本的输出。优势 = 某教师比
        #     组内平均更对 -> 只保留正优势的教师项做 KL; 教师全一致 -> 优势恒 0(不产生梯度),
        #     教师吵翻 -> 样本被加权。多教师的价值就是"分歧度", 而不是更多目标。
        "group_mode": "augment",
        "group_size": 8,                 # G: 每个样本的视图数
        "augment_modes": ["identity", "crop", "flip", "color", "cutout", "rotate"],
        "severity": "mid",               # light | mid | heavy
        # 视图前向的 BN 口径: eval(历史, 总体统计量) | batch(批内统计量, 与训练主前向同口径)。
        # CIFAR-32 实测: eval 口径下 all_wrong 0.85 而训练前向 clean acc 0.90, 差 8 倍。
        "view_bn": "eval",
        # dec 的显式系数(1.0 = 历史行为)。PG 目标无上界: CIFAR 实测 dec -0.38 -> -11.6,
        # grad_norm 3.0 -> 54.5, 四臂全崩; 小模型/高 lr 上应取 0.05~0.1。
        "dec_lambda": 1.0,
        # B12(12-02 审计): dec 求梯度的目标位。label = 历史口径(真类 log p(y));
        # fixed_ref/hybrid_ref 下负优势会压低 p(y), 等于在难样本上教模型更错。
        # pred = 策略梯度正确口径(视图预测的类 log p(pred)), 判对时两者逐位相同。
        "dec_target": "label",
        "reward": {
            "correctness": True,         # r += 1[pred==y]
            "teacher_agreement": 1.0,    # lambda_T: T_cf 认可度(主密集项)
            "clean_consistency": 0.5,    # lambda_C: 与干净视图同判且都对
            "consistency_mode": "plain",  # plain(只要与干净视图同判) | conjunctive(M2: 同判 ∧ 两边都判对)
            "teacher_agreement_mode": "plain",  # T 路的合取门: plain(与教师影子同判即得分) | conjunctive(同判 ∧ 双方都判对)
            "mode": "binary",            # binary(0/1 求和) | ranked(E3: 组内名次 rank/(G-1))
            # correctness 那一路的形态。默认 margin(正确类 logit 与组内次大 logit 之差,
            # tanh 压到 [-1,1]): 连续量, 组内几乎不会全相等, 同时满足"组内有差异"与
            # "方向与正确性单调"。binary(1[pred==y]) 仍可选(能跑, 只是分辨率只有对/错
            # 两档): 只开 correctness 一路时 relu(adv)=(1-p)·C, 同组所有判对视图权重
            # 完全相同(等权退化), 运行时会打一次性 WARN, 要分辨率请用 margin。
            "correctness_mode": "margin",
            "margin_temp": 1.0,          # margin 的 tanh 温度: 越大越陡, 1.0 约等于把
                                         # |margin|>3 的样本饱和到 ±1
            # KL 当 reward(与 soft_distill 的"KL 当 loss"是两件事):
            #   loss   —— 对整个 batch 约束"贴教师分布", 压缩段与 CE 抢容量(7 期实测掉分);
            #   reward —— 只在组内比较"哪个视图更像教师", 组内 z-score 吸收量级
            #            (否则原始 KL 随压缩放大, fixref 0.167->27.05 就是反例)。
            # 需要 teacher.cf.enabled=true(cf 影子提供逐视图教师 logits)。
            "teacher_kl": 0.0,           # lambda_KL: 0=关(默认, 行为逐字节不变); 先试 0.5
            "kl_temp": 2.0,              # KL 温度: 与 soft_distill.temp 同口径, 乘 T^2 还原
        },
        "advantage": {
            "normalize_std": False,      # False = Dr.GRPO 形式(去 std)
            "mode": "positive",          # positive(只留正) | signed | fixed_ref | hybrid_ref(退化组才用固定参考)
            "decouple_norm": False,      # E2: 三路 reward 先各自组内 z-score 再加权(GDPO)
            # 232: 只在"对错混合"的组给优势, 全对/全错组优势置 0。
            # 动机: margin_temp>1 解饱和后, "两视图都对但 margin 一大一小"的组会拿到
            # 非零优势 = 奖励置信度(v168/v169 ep12 训练集 acc 同步崩即此), boundary_only 掐掉它。
            "boundary_only": False,
        },
        # soft_distill(mode=soft_distill 时生效): 纯一致性蒸馏, 不走 reward;
        # 教师固定为干净视图(views[0]=identity)在同一 BN 模式下的分布, detach。
        "soft_distill": {
            "temp": 2.0,        # 温度 T: 越大目标越软、梯度越温和
            "every_steps": 1,   # 每 N 步施加一次(1=每步, 用于降低强度/开销)
            # 教师来源: self(默认, 干净视图在 BN-eval 下的分布, detach)
            #           hist(历史教师 pool 的 primary, 断开"自己教自己"的退化路径)
            # 依据 11-22 A6 实测: self 教师下 52 期 r_eff 35.67->1.40、每层 participation≈1、
            # val 0.27 —— 无 EMA/predictor 的自蒸馏只有"把表征压成一条方向"这一个最小解。
            "teacher": "self",
        },
        # teacher_group(group_mode=teacher 时生效): 组内成员 = 教师池全体。
        "teacher_group": {
            "temp": 2.0,            # KL 温度(与学生 logp 同温, 乘 T^2 还原)
            "normalize_std": False, # True = 优势除组内 std(教师数少时只有 ±1 两档, 建议 False)
            "min_teachers": 2,      # 少于这个数就跳过(组内无分歧可言)
            # 样本筛选: 三档互相独立、均为"与"关系, 全部可调(不再写死任何一个)。
            #   all_right  : 教师全对(组内无分歧) -> 默认剔除, 不占分母;
            #                all_right_need_student=true 时再要求"学生也已答对"(纯冗余样本)。
            #   student_right: 学生已答对的样本整体剔除(只教学生还不会的)。
            #   all_wrong  : 教师全错。默认 **False = 保留**(它们权重本就恒 0, 不进损失),
            #                同时可落 hard_bank, 后期当训练样本 / 加教师用。
            "mask": {"all_right": True, "all_right_need_student": True,
                     "student_right": False, "all_wrong": False},
            # 教师全错样本的收集口: save_tensors=true 时把 (x, y) 存到 out_dir/hardbank/
            "hard_bank": {"enabled": False, "save_tensors": False,
                          "every_steps": 100, "max_dumps": 20},
        },
        "ref_kl": {                      # 压缩后策略漂移的锚(GRPO 里唯一剩下的 ref 位)
            "enabled": False,
            "beta": 0.03,
            # mode=legacy: 旧口径(forward KL @T=1, 无样本权重, beta 常数, 塞进 dec 被 I1 gate 缩放)
            # mode=gap:    独立项(不受 gate) + 教师正确门控的学生缺口权重 + beta 随 spars 退火
            # 依据 11-22: ref_kl ep1-20->ep31-41 放大 4.09x 而 beta 恒定; 教师错的样本放大权重
            # 等于让学生拟合教师的错误分布, 所以必须先 1[教师对] 门控。
            # mode=legacy: 旧口径(forward KL @T=1, 无样本权重, beta 常数, 塞进 dec 被 I1 gate 缩放)
            # mode=gap:    独立项(不受 gate) + 教师正确门控的学生缺口权重 + beta 随 spars 退火
            # mode=sample_w: 不蒸馏教师分布、不算 KL —— 监督学习本来就有真标签, 再对 logits
            #              做 KL 等于加第二个多余目标。只用教师做"样本损失加权":
            #              w_i = frac_i * (1-p_s(y_i))^(1/T), 批次均值归一 1 后重新加权 CE。
            #              frac 高=教师都说对(标签可信), 缺口大=学生还没学会(有梯度空间)。
            #              此模式下 beta 不生效(w 自带强度), weight_mode 固定按投票口径。
            "mode": "legacy",
            "spars_max": 0.30,           # beta_sched=linear_to0 时的满退火点
            "spars_on": 0.25,            # beta_sched=spars_gate 时的开锚点
            "beta_sched": "none",        # none | linear_to0 | spars_gate
            "weight_mode": "none",       # none | teacher_gap | teacher_frac
            "weight_temp": 1.0,          # sample_w: 缺口项温度 T, 越大越平滑(T->inf 只剩 frac)
            "w_clip": 0.0,               # sample_w: >0 时样本权重上限裁到该值(0=不裁)
            "weight_dir": "gap",         # sample_w: gap(学生缺口主导, 现状) | near(学生会做的近样本主导, A/B 反向)
            # sample_w 的第三项: 逐样本 KL(教师共识 || 学生)。ref_kl 不否决, 而是降维成
            # 样本筛选输入 —— 分歧越大=学生错得越远/信息量越高; k/(k+tau) 做饱和,
            # 防止"学生自信地错"这种大 KL 样本把批次权重带爆。tau=0 关闭旧行为不变。
            "kl_temp": 0.0,             # >0 时启用; 半饱和点(单位=nat, 0.3~1.0 合理)
            "kl_gamma": 0.0,            # 该项的指数(1.0 = 线性并入)
            "kl_clip": 0.0,             # >0 时对 k/(k+tau) 再取上限
        "max_teachers": 3,           # teacher_frac 时参与投票的教师数上限
        "frac_min": 0.0,             # 投票占比低于此值直接清零(硬筛)
        },
        # I1 蒸馏课程: 按压缩进度门控蒸馏强度(默认关)。
        # 依据: 11-19 实测 A1/A5 的峰值都出现在 spars<=0.06, 崩盘起点都在 spars 0.09~0.16,
        # 而全程无蒸馏的 C0 跑满 0.2991 仍稳在 0.8770 -> 蒸馏在轻压缩阶段有价值、在重压缩
        # 阶段反而是破坏源。门控把"全程等权"改成"只在前段生效"。
        "gate": {
            "enabled": False,
            "mode": "hard",              # hard(达到阈值直接关) | cosine(线性衰减, 阈值处归零)
            "max_sparsity": 0.10,        # 剪枝比例达到该值即视为重压缩阶段
            # driver=progress 时改用"训练进度比例"当自变量: 长周期(160ep)下稀疏
            # 度前段涨得慢, 强度会一直卡在满档, 这是 160 期臂早期落后的直接原因。
            "driver": "sparsity",          # sparsity | progress
            "max_progress": 0.6,           # driver=progress 时, 到该进度比例归零
        },
    },

    # ---------------- 表征层 ----------------
    "feature": {
        "enabled": False,
        "mode": "chan_kl",               # chan_kl | attention | mgd | rkd
        "taps": ["layer2", "layer3", "avg_pool"],   # 特征取点; 可写 ["auto"] 由 tap_level 推导
        "tap_level": "stage",            # stage | block: taps=["auto"] 时按粒度自动展开
        "divergence": "forward",         # forward(FKL) | reverse(RKL) (仅 chan_kl)
        "budget": "sensitivity",         # uniform | sensitivity
        "alpha": 1.0,
        # 性能: 特征层每步额外一次学生前向 + 一次教师前向(84~90s/期的主要成本)。
        # every_steps>1 时每 N 步才施加特征项; 默认 1 = 与原行为逐字节一致。
        "every_steps": 1,
        "target_ratio": 0.0,             # >0 时把特征项自动缩放到 target_ratio*CE
        # AT: 通道维聚合后的空间 attention。p=2 对应 AT 原论文的平方和。
        "attention": {"p": 2.0, "norm": "l2", "loss": "mse"},
        # MGD: 遮住学生特征后用小 generator 重建教师完整特征；generator 只训练期存在。
        # loss=mse:  历史口径, 逐通道平方误差。
        # loss=partial: Overhaul 口径, 只罚"学生响应低于教师"的通道 —— 被剪死的通道
        #   响应恒为 0, 用 mse 等于在惩罚剪枝本身。
        # persist: generator 缓存的 key 口径。epoch=按教师 epoch(历史行为, 每期新建一套
        #   随机初始化的 generator, 这是"每期起始 3~5x 冲击"的真正来源);
        #   role=按教师角色(dense/nearest/random), 角色不变则 generator 跨期延续。
        "mgd": {"mask_ratio": 0.5, "lr": 0.001, "loss": "mse", "persist": "epoch",
                # norm/energy: 重建误差除以教师能量, 量级恒 O(1), 避免 raw 漂 3~4 个
                # 数量级时全局重标定把倍率压到 1e-4(该项事实空转)。
                # sat_clip: 相对化后距离饱和处(term->1)梯度恒定, clamp 到上限使超界梯度为 0。
                "norm": "none", "sat_clip": 0.0,
                # mask_mode=pruned: 遮罩对齐"本期已被剪掉的通道", 而不是随机像素。
                # 依据: 剪枝通道的 conv 权重恒为 0, mask 从 tap 的 conv2.weight 反推。
                "mask_mode": "random",
                # domain=alive: 只在存活通道域内遮挡并计算损失(教师同域置零),
                # 被剪死通道不再成为重建目标; full=历史全图口径。
                "domain": "full",
                # dead_weight(仅 domain=alive 生效): >0 时死通道不整列排除, 而是只按
                # 这个权重保留监督(教师目标不置零)。0=历史硬掩码。用于把"排除死通道"
                # 这个想法与"硬排除"这个操作分开; 13 期实测硬掩码在 0.625 判负 17.3pt。
                "dead_weight": 0.0},
        # RKD: 只约束样本间距离结构，不要求通道一一对应。
        "rkd": {"distance": "l2"},
        # 按压缩进度缩放特征项（progressive 的首个近似；逐 block 版本另做）。
        # 注意: alpha / schedule 都是乘在特征**损失**上的, 而 target_ratio>0 时全局
        # 重标定会把任何统一倍数抵消掉(raw 变大 -> scale 同比例变小, 占比恒等于
        # target_ratio)。要改总强度只能改 target_ratio 本身 —— pulse 就是为此而设。
        "schedule": {"enabled": False, "mode": "progressive",
                     "start_sparsity": 0.0, "end_sparsity": 0.15,
                     "driver": "sparsity",   # sparsity | progress
                     "start_progress": 0.0, "end_progress": 0.5,
                     "pulse": {"enabled": False, "peak": 1.5, "steps": 100}},
        # F6 S2H(soft->hard): 与压缩过程本身对齐的蒸馏。同一份潜在权重跑两次前向 ——
        # soft 侧关掉 fake-quant(`quant_layers.quant_bypass`), hard 侧正常量化 —— 让 hard
        # 去对齐 soft 的特征。两边同权重、同 BN(eval), 所以落差**只来自量化**; 剪枝造成的
        # 通道 0 响应两边都有, 不会被当成落差。成本 = 每 every_steps 多两次前向。
        # cooldown_scale: 冷却期结构冻结, 落差只剩量化, 与"自蒸馏锚"重叠, 按此系数降权。
        "s2h": {"enabled": False, "every_steps": 20, "target_ratio": 0.05,
                "cooldown_scale": 0.2, "loss": "mse"},
        # 多教师特征蒸馏: 用 student-teacher 的 linear CKA 作为教师权重。
        # floor 保证任何教师都不会被置零; 权重先 softmax 再抬 floor, 最后归一化。
        "teacher_weight": {
            "enabled": False,
            # cka | uniform | dispute
            # dispute: 权重不只反映"学生-教师相似度", 还反映"教师之间是否吵" ——
            #   先按 cka/uniform 得到基础权重, 再乘 exp(-‖f_t - c‖/tau)(c=加权共识),
            #   偏离共识越远的教师权重越小。教师多而一致 = 稳定信号; 教师吵 = 该 tap
            #   的监督本身不可靠, 让靠近共识的教师主导。
            "mode": "cka",               # cka | uniform | dispute
            "disp_tau": 1.0,             # dispute 的相对分歧温度(‖·‖/‖c‖ 量级通常 0.05~0.5)
            "temperature": 0.1,          # 越小越集中
            "floor": 0.05,               # 每个教师的最小权重
            "ema": 0.9,                  # CKA 权重的滑动平均系数
            "every_steps": 100,          # 每 N step 重算一次 CKA; 其余 step 复用缓存
            "log_every_epochs": 1,       # 逐 epoch 写 teacher_signals.jsonl
        },
        # 逐 tap 量级归一化: block 级 taps 的原始量级能差 30 倍以上
        # (layer1 block ~1.0 vs layer3 block ~0.03), 不归一化时全局 target_ratio
        # 会被浅层独占。开启后每个 tap 先除以自己的 EMA 量级, 贡献相当。
        # clamp_max: 归一化结果的上限(0=关闭)。除以自身 EMA 是正反馈 —— 表示一坍缩、
        #   原始量级变小, 除出来的值反而变大, 该 tap 会独占整块预算并加速坍缩。
        "tap_norm": {"enabled": False, "ema": 0.9, "clamp_max": 0.0,
                     # ref_floor: 归一化分母(自身 EMA)不低于"该 tap 首次观测值的 ref_floor 倍",
                     #   0=关闭。分母是唯一会被坍缩带走的量 —— 一旦 tap 表示塌了, EMA 跟着塌,
                     #   分母变小 -> 归一化值被动放大 -> 更狠地压这个已塌的 tap(自激发)。
                     #   加下限后, 塌了的 tap 只会拿到更小的权重, 不会反过来抢预算。
                     "ref_floor": 0.0},
        # scale_guard: 全局重标定(把特征项钉到 CE×target_ratio)的增长限速。
        #   每期第一步算一次锚点, 期内固定; 锚点相对上一期最多变 max_growth 倍(0=关闭, 逐步重标定)。
        #   没有限速时, 任一 tap 坍缩 -> 总原始量级骤降 -> 倍率在期内暴涨 20 倍以上
        #   (block 臂 ep9: feat_scale 0.0015 -> 0.0346), 剩下的 tap 被超额放大 -> 过冲 -> 再坍缩。
        "scale_guard": {"max_growth": 0.0,
                       # track: epoch(默认, 期内冻结锚点) / step(期内也跟 want)。
                       #   实现见 runtime._feature_loss_v2 1617-1640; 此前未登记进 defaults,
                       #   任何 yaml 写 track 都会被 strict 校验判未知键而解析失败(死键)。
                       "track": "epoch",
                       # 防爆/防塌保护(runtime._feature_loss_v2 1575-1609): 原始量级跌破
                       #   collapse_ratio*EMA 或超出 explode_ratio*EMA 时跳过该步; 连续
                       #   explode_recover_steps 步异常则重置 EMA 接受新稳态。之前三键未登记,
                       #   任何 yaml 写它们都会被 strict 校验判未知键 -> 解析失败, 保护无法启用
                       #   (track=step 的 ep13 崩塌即因此静默发生)。0 = 关闭, 行为与旧版一致。
                       "collapse_ratio": 0.0,
                       "explode_ratio": 0.0,
                       "explode_recover_steps": 0},
    },

    # ---------------- 参数层 ----------------
    "weight": {
        "enabled": False,
        "epsilon0": 0.01,                # 基础半径
        "kappa": 1.0,                    # epsilon_lc = epsilon0 * (s_bar/s_lc)^kappa
        "schedule": "tighten",           # tighten(压缩事件收紧+余弦放开) | constant | ratchet
        "anchor": "pre_compression",     # pre_compression | init | rolling
        "eps_floor": 0.0,                # ε 的绝对下限(0=关闭, 防止范数小的层被锁死)
        # ratchet(W1)专用: eps_t = clamp(kappa * dev_{t-1}, eps_floor, eps_cap)。
        # dev 用上一步/上一期的 w_dev_p90, 0=不设上限。eps_cap 只在 ratchet 下生效。
        "eps_cap": 0.0,
        # eps_auto: 半径跟优化器实际单步位移走, 不用手调 epsilon0。
        # eps = max(eps, eps_auto_mult * 单步相对位移_p90 的 EMA), 上限仍受 eps_cap。
        # 起因: SGD lr0.01 下固定 eps0=0.01 让 44/44 个张量每步全量越界, 训练被钳死。
        "eps_auto": False,
        "eps_auto_mult": 8.0,
        # mode: hard = 事后硬投影(历史行为) | soft = 越界量的平滑平方惩罚(有梯度回拉)
        #      | quant = W4 量化球: 罚 |w-Q(w)|, 与球心无关(不打教师, 不设锚点)
        "mode": "hard",
        "soft_beta": 0.05,               # soft 专用: 惩罚系数(相对越界量的平方)
        # W4 量化球专用: 格点按 per-tensor absmax 的 2^(bits-1)-1 等分。
        # quant_delta 是"允许的格距以内残差"(0=纯把它往格点拉), 单位=格距。
        "quant_bits": 8,
        "quant_beta": 0.05,
        "quant_delta": 0.0,
        # ---- 谱几何(S1/S2/S3, 2026-11-25)----
        # 原来的球是 per-tensor Frobenius、各向同性; 这里是同一套 eps 下的不同几何:
        #   none      = 旧行为(逐位不变)
        #   radius    = 越界判据用谱范数 σ_max 而不是 ‖·‖_F(整体等比缩放逻辑不变)
        #   ellipsoid = 逐右奇异方向给相对预算 ε·σ_j; 大奇异方向预算大、零空间预算小
        #   subspace  = 在 ellipsoid 之上只允许前 r 个奇异方向动(其余分量直接置零)
        #   order     = 谱序守恒: 逐方向预算取**同一个绝对值** ε‖a‖_F/√r(不随当前 σ_j 放大),
        #               于是"主方向继续膨胀"被禁止, 只允许把预算花在别的方向上 ->
        #               谱形状(σ_i/σ_1)不被压缩过程改写。与 ellipsoid 的差别就是这一项:
        #               ellipsoid 的 ε·σ_j 恰好允许主方向同比例漂移, 实测会把能量更挤向主方向
        #               (shape_rho 0.785->0.743), 精度好但"守恒"名不副实。
        "spectral": {
            "mode": "none",
            "rank_ratio": 0.99,          # subspace 保留到多少能量
            "power_iters": 6,            # radius 档幂迭代次数
            "min_dim": 8,                # 小于该维度的张量不参与(SVD 没意义)
            # 剪枝层(整行输出通道被置零)默认被 valid 判据整层跳过, 谱约束射程为 0;
            # 打开后改为"只在存活行子矩阵上投影"(锚受限谱 A_s=anchor[keep]), 零行保持零。
            "mask_inner": False,
        },
    },

    # ---------------- 压缩事件后的强度缓升 ----------------
    "ramp": {
        "enabled": False,                # 与其余机制一致: 默认全关
        "steps": 20,                     # 剪枝后 N 步内 0->1 线性升(实测事件处 KL 涨 3~6 倍)
    },

    # ---------------- 诊断(只读) ----------------
    "diagnostics": {
        "effective_rank": {              # I5: 用有效秩判压缩是否该停
            "enabled": False,
            "p_star": 0.9,               # r_eff 阈值
            "every_steps": 50,
            "warn_drop": 0.3,            # 相对峰值的跌幅超过该比例就打 [REFF][WARN](每期最多一次)
        },
        "probe": {                       # 剪枝结构变更探针: 逐 epoch 记录输出/权重/BN
            "enabled": False,
            "every_epochs": 1,
            "batches": 1,
            "layers": ["layer1", "layer2", "layer3"],
        },
        "probe_gated": {                 # 归零快路径的 A/B 对照开关
            # default False = 走快路径: decision.gate 或 feature.schedule 归零时,
            #   不再执行 G*B 学生前向 / 教师前向 / 特征双前向(省 ~18s/期)。
            # True = 退化为旧行为(照跑前向再把权重乘成 0), 用来保留 D_group /
            #   all_right 等诊断量, 或验证"跳过的确实只有乘 0 的那部分"。
            "enabled": False,
        },
        "jsonl": {                       # 机制体检: 逐 N 步写中间量, 判"机制是否在空转"
            "enabled": False,
            "every_steps": 5,
        },
    },
}

# 允许的枚举值(校验用)
ENUMS = {
    "teacher.source": ["trajectory", "none"],
    "teacher.hist.coordinate": ["compression", "epoch_even"],
    "teacher.hist.pick": ["earliest", "mid", "end"],
    "teacher.cf.implement": ["shadow", "none"],
    "decision.severity": ["light", "mid", "heavy"],
    "decision.view_bn": ["eval", "batch"],
    "decision.dec_target": ["label", "pred"],
    "decision.advantage.mode": ["positive", "signed", "fixed_ref", "hybrid_ref"],
    "decision.mode": ["pg", "soft_distill"],
    "decision.group_mode": ["augment", "teacher"],
    "decision.soft_distill.teacher": ["self", "hist"],
    "decision.reward.mode": ["binary", "ranked"],
    # binary 保留为可选(能跑但组内分辨率只有 0/1, 只开 correctness 一路时等权退化,
    # 运行时打一次性 WARN); 默认值见 DEFAULTS 里的 margin
    "decision.reward.correctness_mode": ["binary", "margin"],
    "decision.reward.consistency_mode": ["plain", "conjunctive"],
    "decision.reward.teacher_agreement_mode": ["plain", "conjunctive"],
    "decision.gate.mode": ["hard", "cosine"],
    "feature.mode": ["chan_kl", "attention", "mgd", "rkd"],
    "feature.attention.norm": ["l2", "mean"],
    "feature.attention.loss": ["mse", "smooth_l1"],
    "feature.rkd.distance": ["l2", "angle"],
    "feature.mgd.loss": ["mse", "partial", "cosine"],
    "feature.mgd.norm": ["none", "energy"],
    "feature.mgd.mask_mode": ["random", "pruned"],
    "feature.mgd.domain": ["full", "alive"],
    "feature.mgd.persist": ["epoch", "role"],
    "feature.scale_guard.track": ["epoch", "step"],
    "feature.s2h.loss": ["mse"],
    "feature.schedule.mode": ["progressive", "decay"],
    "feature.divergence": ["forward", "reverse"],
    "decision.ref_kl.mode": ["legacy", "gap", "sample_w"],
    "decision.ref_kl.beta_sched": ["none", "linear_to0", "spars_gate"],
    "decision.ref_kl.weight_mode": ["none", "teacher_gap",
                                       "teacher_frac", "teacher_frac_gap"],
    "feature.budget": ["uniform", "sensitivity"],
    "feature.teacher_weight.mode": ["cka", "uniform", "dispute"],
    "weight.schedule": ["tighten", "constant", "ratchet"],
    "weight.anchor": ["pre_compression", "init", "rolling"],
    "weight.mode": ["hard", "soft", "quant"],
    "weight.spectral.mode": ["none", "radius", "ellipsoid", "subspace", "order"],
}

VALID_TAPS = ["layer1", "layer2", "layer3", "layer4", "avg_pool"]


# ===========================================================================
# 工具
# ===========================================================================
def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _unflatten(flat):
    root = {}
    for key, val in flat.items():
        cur = root
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
    return root


def _set_path(cfg, path, value):
    cur = cfg
    parts = path.split(".")
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            raise KeyError(f"路径不存在: {path} (在 '{p}' 处断了)")
        cur = cur[p]
    if parts[-1] not in cur:
        raise KeyError(f"路径不存在: {path}")
    cur[parts[-1]] = value


def _get_path(cfg, path):
    cur = cfg
    for p in path.split("."):
        cur = cur[p]
    return cur


def _coerce(value, ref):
    """按默认值的类型把 yaml/命令行里的值转过去。"""
    if isinstance(ref, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(ref, int) and not isinstance(ref, bool):
        return int(value)
    if isinstance(ref, float):
        return float(value)
    if isinstance(ref, list):
        if isinstance(value, str):
            return [s.strip() for s in value.split(",") if s.strip()]
        return list(value)
    return value


# ===========================================================================
# 解析 / 校验
# ===========================================================================
class DistillConfigError(ValueError):
    pass


def _check_keys(raw, schema, prefix=""):
    """未知键 -> 报错并给出最接近的合法键; 缺失键由 defaults 补。"""
    for k, v in raw.items():
        if k.startswith("_"):
            continue            # 内部键(_warnings 之类)不参与校验, 保证旧快照可读回
        if k not in schema:
            legal = list(_flat(schema).keys())
            near = difflib.get_close_matches(f"{prefix}{k}", legal, n=3, cutoff=0.6)
            hint = f", 形近的合法键: {near}" if near else ""
            raise DistillConfigError(f"未知键 '{prefix}{k}'{hint}")
        if isinstance(schema[k], dict):
            if not isinstance(v, dict):
                raise DistillConfigError(f"'{prefix}{k}' 应当是块(dict), 收到 {type(v).__name__}")
            _check_keys(v, schema[k], prefix + k + ".")


def resolve(raw=None, strict=True):
    """把 yaml 里的 distill 块解析成"默认值 + 覆盖"的完整配置。

    strict=True 时未知键报错; strict=False 时忽略未知键(不建议)。
    """
    cfg = copy.deepcopy(DISTILL_DEFAULTS)
    if not raw:
        return cfg
    if strict:
        _check_keys(raw, DISTILL_DEFAULTS)
    for k, v in raw.items():
        if k.startswith("_"):
            continue            # 内部键(如 _warnings)忽略, 保证 yaml 快照可往返
        if k not in DISTILL_DEFAULTS:
            continue
        if isinstance(v, dict):
            cfg[k] = _merge(cfg[k], v)
        else:
            cfg[k] = _coerce(v, DISTILL_DEFAULTS[k])
    validate(cfg)
    return cfg


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = _coerce(v, out.get(k, v))
    return out


def validate(cfg):
    """跨字段一致性校验。所有断言都以"开关组合仍合法"为前提。"""
    flat = _flat(cfg)

    for path, allowed in ENUMS.items():
        if flat.get(path) not in allowed:
            raise DistillConfigError(f"{path}={flat.get(path)!r} 不合法, 可选 {allowed}")

    # 数值范围
    if not (0.1 <= flat.get("decision.reward.margin_temp", 1.0) <= 20.0):
        raise DistillConfigError("decision.reward.margin_temp 应在 [0.1, 20]")
    if not (0.0 <= float(flat.get("decision.dec_lambda", 1.0)) <= 10.0):
        raise DistillConfigError("decision.dec_lambda 应在 [0, 10]")
    if not (0.0 <= flat["decision.reward.teacher_agreement"] <= 5.0):
        raise DistillConfigError("decision.reward.teacher_agreement 应在 [0, 5]")
    if not (0.0 <= flat["decision.reward.clean_consistency"] <= 5.0):
        raise DistillConfigError("decision.reward.clean_consistency 应在 [0, 5]")
    if not (0.0 <= flat["decision.reward.teacher_kl"] <= 5.0):
        raise DistillConfigError("decision.reward.teacher_kl 应在 [0, 5]")
    if not (0.1 <= flat.get("decision.reward.kl_temp", 2.0) <= 10.0):
        raise DistillConfigError("decision.reward.kl_temp 应在 [0.1, 10]")
    if not (0.0 <= flat["decision.ref_kl.beta"] <= 1.0):
        raise DistillConfigError("decision.ref_kl.beta 应在 [0, 1]")
    if not (0.0 < flat["decision.soft_distill.temp"] <= 10.0):
        raise DistillConfigError("decision.soft_distill.temp 应在 (0, 10]")
    if flat["decision.soft_distill.every_steps"] < 1:
        raise DistillConfigError("decision.soft_distill.every_steps 至少为 1")
    for _p in ("decision.gate.driver", "feature.schedule.driver"):
        if flat.get(_p) not in ("sparsity", "progress"):
            raise DistillConfigError(f"{_p}={flat.get(_p)!r} 只能是 sparsity|progress")
    if not (0.0 < float(flat.get("decision.gate.max_progress", 0.6)) <= 1.0):
        raise DistillConfigError("decision.gate.max_progress 应在 (0, 1]")
    if not (0.0 < flat["decision.gate.max_sparsity"] <= 1.0):
        raise DistillConfigError("decision.gate.max_sparsity 应在 (0, 1]")
    if not (0.0 < flat["weight.epsilon0"] <= 1.0):
        raise DistillConfigError("weight.epsilon0 应在 (0, 1]")
    if not (0.0 <= flat.get("weight.eps_floor", 0.0) <= 1.0):
        raise DistillConfigError("weight.eps_floor 应在 [0, 1]")
    if not (0.0 < float(flat.get("weight.eps_auto_mult", 8.0)) <= 64.0):
        raise DistillConfigError("weight.eps_auto_mult 应在 (0, 64]")
    if not (0.0 <= flat["weight.kappa"]):
        raise DistillConfigError("weight.kappa 应 >= 0")
    if not (2 <= int(flat["weight.quant_bits"])):
        raise DistillConfigError("weight.quant_bits 应 >= 2; 1-bit 需独立的二值量化格点实现")
    if not (0 <= flat["ramp.steps"] <= 200):
        raise DistillConfigError("ramp.steps 应在 [0, 200]")
    if not (0.0 < flat["diagnostics.effective_rank.p_star"] < 1.0):
        raise DistillConfigError("diagnostics.effective_rank.p_star 应在 (0,1)")
    if not (0.0 < flat["diagnostics.effective_rank.warn_drop"] < 1.0):
        raise DistillConfigError("diagnostics.effective_rank.warn_drop 应在 (0,1)")

    modes = flat["decision.augment_modes"]
    if not isinstance(modes, list) or len(modes) == 0:
        raise DistillConfigError("decision.augment_modes 不能为空")
    if "identity" not in modes:
        raise DistillConfigError("decision.augment_modes 必须包含 identity(干净视图)")

    # ---- 依赖关系: 只在"相关开关确实开着"时检查
    if flat["feature.enabled"] and not flat["teacher.hist.enabled"]:
        raise DistillConfigError(
            "feature.enabled=true 需要 teacher.hist.enabled=true: 特征锚只能来自可靠教师")
    if flat["decision.ref_kl.enabled"] and not flat["teacher.hist.enabled"]:
        raise DistillConfigError(
            "decision.ref_kl.enabled=true 需要 teacher.hist.enabled=true: ref 位用 T_hist")

    if flat["decision.enabled"]:
        if flat["decision.group_size"] < 2:
            raise DistillConfigError("decision.group_size 至少为 2, 否则组内无优势可言")
        if flat["decision.group_size"] > 32:
            raise DistillConfigError("decision.group_size 过大(>32), 单步成本不可接受")
        # group_mode=teacher 时组内成员是教师, reward 三路完全不参与 -> 不做这两条交叉校验
        _dmode = str(flat.get("decision.mode", "pg"))
        if str(flat["decision.group_mode"]) == "teacher":
            if flat["decision.teacher_group.min_teachers"] < 2:
                raise DistillConfigError(
                    "decision.teacher_group.min_teachers 至少为 2(组内无分歧则无优势)")
        elif _dmode == "soft_distill":
            pass  # 软蒸馏只算 KL, reward/advantage 整块不参与, 不做这两条交叉校验
        elif flat["decision.reward.teacher_agreement"] > 0 and not flat["teacher.cf.enabled"]:
            raise DistillConfigError(
                "reward.teacher_agreement>0 需要 teacher.cf.enabled=true: "
                "该奖励项来自 T_cf 的逐视图认可度; 若要关 T_cf 请把该项置 0")
        elif flat["decision.reward.teacher_kl"] > 0 and not flat["teacher.cf.enabled"]:
            raise DistillConfigError(
                "reward.teacher_kl>0 需要 teacher.cf.enabled=true: "
                "KL reward 用 cf 影子的逐视图教师 logits 当参照")

    if flat["feature.enabled"]:
        if flat["feature.tap_level"] not in ("stage", "block"):
            raise DistillConfigError("feature.tap_level 只能是 stage 或 block")
        for t in flat["feature.taps"]:
            # taps=["auto"] 时由 tap_level 在 runtime 里按模型结构展开
            if str(t) == "auto":
                continue
            # 允许 stage 级(layer1..4/avg_pool) 与 block 级("layer2.0" 这类子模块路径)
            _ok = t in VALID_TAPS or re.fullmatch(r"layer\d+\.\d+", str(t)) is not None
            if not _ok:
                raise DistillConfigError(
                    f"feature.taps 含未知层 '{t}', 可选 {VALID_TAPS}、'auto' 或 block 级 'layerN.K'")
        if flat["feature.attention.p"] <= 0:
            raise DistillConfigError("feature.attention.p 应 > 0")
        if not (0.0 <= flat["feature.target_ratio"] <= 1.0):
            raise DistillConfigError("feature.target_ratio 应在 [0,1]")
        if not (0.0 <= flat["feature.mgd.mask_ratio"] < 1.0):
            raise DistillConfigError("feature.mgd.mask_ratio 应在 [0,1)")
        if flat["feature.mgd.lr"] <= 0:
            raise DistillConfigError("feature.mgd.lr 应 > 0")
        if flat["feature.schedule.enabled"]:
            if not (0.0 <= flat["feature.schedule.start_sparsity"]
                    < flat["feature.schedule.end_sparsity"] <= 1.0):
                raise DistillConfigError(
                    "feature.schedule 需满足 0 <= start_sparsity < end_sparsity <= 1")

    # ---- master switch: 子开关开着但总开关关着, 只提醒不报错(便于整块复制)
    # 注意: 只在 collect_warnings() 里提示, **不得往 cfg 里写**。
    # 早先把 "distill.enabled=false, 子开关不生效" 写进 cfg["_warnings"],
    # 结果 run_config.yaml 快照里多了一个非 schema 键, 再读回来会被
    # _check_keys() 判成"未知键" -> 配置无法往返。这是踩过的坑。
    return cfg


def collect_warnings(cfg):
    """返回"能跑但要注意"的提示列表(不修改 cfg)。"""
    out = []
    flat = _flat(cfg)
    if not cfg.get("enabled"):
        minors = [k for k, v in flat.items()
                  if k.endswith(".enabled") and v is True
                  and not k.startswith("diagnostics.")]
        if minors:
            out.append(f"distill.enabled=false, 以下子开关不会生效: {minors}")
    if (cfg["weight"]["enabled"] and cfg["weight"]["schedule"] == "tighten"
            and float(cfg["weight"]["kappa"]) <= 1.0 + 1e-9
            and not cfg["weight"].get("eps_auto", False)):
        # 开了 eps_auto 时半径由实测单步位移决定, 这里的常数半径警告不再适用
        out.append("weight.schedule=tighten 但 kappa<=1.0: "
                   "eps = eps0 * kappa^-progress 恒等于 eps0, 收紧实际没生效")
    return out


# ===========================================================================
# 覆盖(命令行 / 实验脚本)
# ===========================================================================
def apply_overrides(cfg, overrides):
    """按 'a.b.c=value' 覆盖; 类型由默认值推断。"""
    for expr in overrides or []:
        if "=" not in expr:
            raise DistillConfigError(f"覆盖项应为 'path=value', 收到 {expr!r}")
        path, value = expr.split("=", 1)
        path = path.strip()
        if path.startswith("distill."):
            path = path[len("distill."):]
        try:
            ref = _get_path(DISTILL_DEFAULTS, path)
        except KeyError:
            legal = list(_flat(DISTILL_DEFAULTS).keys())
            near = difflib.get_close_matches(path, legal, n=3, cutoff=0.6)
            raise DistillConfigError(f"覆盖路径不存在: {path}, 形近: {near}")
        _set_path(cfg, path, _coerce(value, ref))
    validate(cfg)
    return cfg


# ===========================================================================
# 摘要
# ===========================================================================
def active_switches(cfg):
    """返回实际生效的机制名(受 master switch 约束)。"""
    if not cfg.get("enabled"):
        return []
    out = []
    if cfg["teacher"]["hist"]["enabled"]:
        out.append("T_hist")
    if cfg["teacher"]["cf"]["enabled"]:
        out.append("T_cf")
    if cfg["decision"]["enabled"]:
        out.append("决策层(软目标一致性)"
                   if str(cfg["decision"].get("mode", "pg")) == "soft_distill"
                   else "决策层(视图组+GRPO)")
    if cfg["feature"]["enabled"]:
        out.append("表征层(特征KL)")
    if cfg["weight"]["enabled"]:
        out.append("参数层(ε-球)")
    if cfg["diagnostics"]["effective_rank"]["enabled"]:
        out.append("I5(r_eff)")
    return out


def summary_lines(cfg):
    """给人看的生效摘要(可直接进 train.log)。"""
    lines = []
    if not cfg.get("enabled"):
        lines.append("distill: OFF (训练行为等同纯第2章 DACO)")
        return lines
    lines.append(f"distill: ON  生效机制 = {active_switches(cfg)}")
    t = cfg["teacher"]
    lines.append(
        f"  教师: T_hist={'on' if t['hist']['enabled'] else 'off'}"
        f"(K≤{t['hist']['max_count']}, {t['hist']['coordinate']}, "
        f"mid={t['hist']['require_warmup_mid']}) "
        f"T_cf={'on' if t['cf']['enabled'] else 'off'}({t['cf']['implement']})")
    d = cfg["decision"]
    if d["enabled"]:
        r = d["reward"]
        def _onoff(v):
            return "on" if (v is True or v == 1) else ("off" if (v is False or v == 0) else v)

        def _rkdesc(rk):
            m = str(rk.get("mode", "legacy") or "legacy")
            sch = str(rk.get("beta_sched", "none") or "none")
            wm = str(rk.get("weight_mode", "none") or "none")
            if m == "gap":
                _mt = int(rk.get("max_teachers", 3) or 3)
                _wmt = f"{wm}xT{_mt}" if wm in ("teacher_frac", "teacher_frac_gap") else wm
                return f"[gap:独立项 {_wmt} {sch}@{rk.get('spars_max', 0.30)}]"
            if m == "sample_w":
                _mt = int(rk.get("max_teachers", 3) or 3)
                # 横幅必须反映真实配置: kl_temp>0 时逐样本 KL 会乘进样本权重,
                # 之前硬编码"无KL"在开着 KL 因子时会误导读日志的人(实测 V38 踩到)。
                _kt = float(rk.get("kl_temp", 0.0) or 0.0)
                _kg = float(rk.get("kl_gamma", 0.0) or 0.0)
                _kc = float(rk.get("kl_clip", 0.0) or 0.0)
                if _kt > 0.0 and _kg != 0.0:
                    _kltag = f"KL因子 tau={_kt} gamma={_kg}" + (f" clip={_kc}" if _kc > 0 else "")
                else:
                    _kltag = "无KL因子"
                return (f"[sample_w:{_kltag} 样本加权 fracxgap xT{_mt} "
                        f"T={rk.get('weight_temp', 1.0)}]")
            return "[legacy:进dec]"
        if str(d.get("mode", "pg")) == "soft_distill":
            sd = d.get("soft_distill") or {}
            _tname = str(sd.get("teacher", "self"))
            lines.append(
                f"  决策: mode=soft_distill T={sd.get('temp', 2.0)} "
                f"every={sd.get('every_steps', 1)}step G={d['group_size']} "
                f"severity={d['severity']} teacher={_tname}"
                f" ({'历史教师(FP32) detach' if _tname == 'hist' else '干净视图分布 detach'}, "
                f"不走 reward/advantage) "
                f"ref_KL={'on' if d['ref_kl']['enabled'] else 'off'}(β={d['ref_kl']['beta']})"
                f"{_rkdesc(d['ref_kl'])}")
        else:
            lines.append(
                f"  决策: G={d['group_size']} severity={d['severity']} "
                f"reward=(1:{_onoff(r['correctness'])}/{r.get('correctness_mode','margin')}, "
                f"T:{r['teacher_agreement']}, "
                f"C:{r['clean_consistency']}) "
                f"KL:{r.get('teacher_kl', 0.0)}/T{r.get('kl_temp', 2.0)} "
                f"adv={d['advantage']['mode']}"
                f"(std={d['advantage']['normalize_std']}) "
                f"ref_KL={'on' if d['ref_kl']['enabled'] else 'off'}(β={d['ref_kl']['beta']})"
                f"{_rkdesc(d['ref_kl'])}")
    f = cfg["feature"]
    if f["enabled"]:
        lines.append(f"  表征: mode={f['mode']} taps={f['taps']} "
                     f"{f['divergence']} budget={f['budget']} α={f['alpha']}"
                     + (f" schedule={f['schedule']['mode']}"
                        f"[{f['schedule']['start_sparsity']},{f['schedule']['end_sparsity']}]"
                        if f["schedule"]["enabled"] else ""))
    w = cfg["weight"]
    if w["enabled"]:
        lines.append(f"  参数: ε0={w['epsilon0']} κ={w['kappa']} "
                     f"{w['schedule']} anchor={w['anchor']}"
                     + (f" eps_auto×{w.get('eps_auto_mult', 8.0)}"
                        if w.get("eps_auto") else ""))
    r = cfg.get("ramp") or {}
    if r.get("enabled"):
        lines.append(f"  压缩事件后缓升: {r['steps']} 步")
    if cfg["diagnostics"]["effective_rank"]["enabled"]:
        e = cfg["diagnostics"]["effective_rank"]
        lines.append(f"  I5: p*={e['p_star']} every={e['every_steps']} steps")
    for wmsg in collect_warnings(cfg):
        lines.append(f"  [WARN] {wmsg}")
    return lines


def load_from_yaml(path, overrides=None):
    """从 yaml 文件读 distill 块(文件里没有该块则返回全关配置)。"""
    import yaml
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = resolve(raw.get("distill"), strict=True)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="查看 distill 开关组")
    ap.add_argument("--config", required=False)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if a.config:
        cfg = load_from_yaml(a.config, a.set)
    else:
        cfg = resolve(None)
        if a.set:
            cfg = apply_overrides(cfg, a.set)
    print("\n".join(summary_lines(cfg)))
