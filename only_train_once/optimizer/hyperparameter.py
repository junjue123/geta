DEFAULT_OPT_PARAMS = {
    "sgd": {
        "first_momentum": 0.0,
        "second_momentum": 0.0,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "lmbda": 1e-3,
        "lmbda_amplify": 2,
        "hat_lmbda_coeff": 10
    }
    ,
    "adam": {
        "lr": 1e-3,
        "first_momentum": 0.9,
        "second_momentum": 0.999,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "lmbda": 1e-2,
        "lmbda_amplify": 20,
        "hat_lmbda_coeff": 1e3
    }
    ,
    "adamw": {
        "lr": 1e-3,
        "first_momentum": 0.9,
        "second_momentum": 0.999,
        "dampening": 0.0,
        "weight_decay": 1e-2,
        "lmbda": 1e-2,
        "lmbda_amplify": 20,
        "hat_lmbda_coeff": 1e3
    }
    ,
    # Muon: >=2D 权重走 Newton-Schulz 正交化的动量, 其余(量化参数/1D)走 Adam或普通动量,
    # 见 base_optimizer._compute_grad_variant_muon。first_momentum 默认 0.95(与论文一致),
    # 若 config 显式给 momentum 则以后者为准。
    "muon": {
        "lr": 1e-3,
        "first_momentum": 0.95,
        "second_momentum": 0.0,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "lmbda": 1e-2,
        "lmbda_amplify": 20,
        "hat_lmbda_coeff": 1e3
    }
}

SUPPORT_GRADIENT_ESTIMATES = ['sgd', 'adam', 'adamw', 'muon']
