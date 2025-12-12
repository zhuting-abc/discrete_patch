#!/usr/bin/env python3
"""
VQ-PatchTST分类任务配置文件
"""

from types import SimpleNamespace


def get_classification_config(dataset_name='ETTh1', pred_len=96):
    """获取分类任务配置"""

    # 基础配置
    config = SimpleNamespace(
        # 模型参数
        model='PatchTST_Classifier',
        task='classification',

        # 数据参数
        data=dataset_name,
        root_path='./dataset',
        data_path=f'{dataset_name}.csv',
        features='M',  # M: multivariate, S: univariate
        target='OT',

        # 序列参数
        seq_len=336,
        pred_len=pred_len,
        label_len=0,

        # 模型架构参数
        enc_in=7,  # 输入特征数量
        n_classes=10,  # 分类数量
        d_model=128,
        n_heads=8,
        e_layers=3,
        d_ff=256,
        dropout=0.1,
        activation='gelu',

        # Patch参数
        patch_len=16,
        stride=8,

        # VQ参数
        use_vq=True,
        vq_vocab_size=256,
        vq_embedding_dim=64,
        vq_commitment_cost=0.25,
        codebook_path='./codebook',
        dataset_name=dataset_name,

        # 分类参数
        classification_method='quantile',  # quantile, uniform, kmeans
        classification_loss_weight=1.0,
        vq_loss_weight=0.1,

        # 训练参数
        train_epochs=50,
        batch_size=32,
        learning_rate=0.0001,
        weight_decay=1e-5,
        patience=10,
        lradj='type1',
        use_amp=False,

        # 设备参数
        use_gpu=True,
        gpu=0,
        use_multi_gpu=False,
        num_workers=0,

        # 其他参数
        checkpoints='./checkpoints/',
        use_rev_in=True,
        embed='timeF',
        freq='h',

        # 验证参数
        des='Exp',
        itr=1,
        p_hidden_layers=[2, 1],
        p_hidden_dims=[128, 64],

        # 学习率调度
        fc_dropout=0.05,
        head_dropout=0,
        individual=False,
        revin_affine=False,
        revin_subtract_last=False,

        # 输出参数
        print_every=10,
        save_every=20,
        log_level='INFO'
    )

    # 根据数据集调整配置
    if dataset_name in ['ETTh1', 'ETTh2']:
        config.enc_in = 7
        config.freq = 'h'
        config.seq_len = 336
    elif dataset_name in ['ETTm1', 'ETTm2']:
        config.enc_in = 7
        config.freq = 't'
        config.seq_len = 336
    elif dataset_name == 'weather':
        config.enc_in = 21
        config.freq = 't'
        config.seq_len = 336

    # 根据预测长度调整配置
    if pred_len >= 336:
        config.train_epochs = 100
        config.patience = 15
    elif pred_len >= 192:
        config.train_epochs = 75
        config.patience = 12

    return config


def load_experiment_config(exp_name):
    """加载预定义实验配置"""

    configs = {
        # ETTh1实验配置
        'etth1_96': {
            'dataset_name': 'ETTh1',
            'pred_len': 96,
            'train_epochs': 50,
            'n_classes': 12,
            'classification_method': 'quantile'
        },
        'etth1_336': {
            'dataset_name': 'ETTh1',
            'pred_len': 336,
            'train_epochs': 100,
            'n_classes': 12,
            'classification_method': 'quantile'
        },

        # ETTm1实验配置
        'ettm1_96': {
            'dataset_name': 'ETTm1',
            'pred_len': 96,
            'train_epochs': 50,
            'n_classes': 12,
            'classification_method': 'quantile'
        },
        'ettm1_336': {
            'dataset_name': 'ETTm1',
            'pred_len': 336,
            'train_epochs': 100,
            'n_classes': 12,
            'classification_method': 'quantile'
        },

        # Weather实验配置
        'weather_96': {
            'dataset_name': 'weather',
            'pred_len': 96,
            'train_epochs': 50,
            'n_classes': 12,
            'classification_method': 'quantile'
        },
        'weather_336': {
            'dataset_name': 'weather',
            'pred_len': 336,
            'train_epochs': 100,
            'n_classes': 12,
            'classification_method': 'quantile'
        }
    }

    if exp_name not in configs:
        raise ValueError(f"Unknown experiment: {exp_name}")

    return configs[exp_name]


def get_experiment_name(args):
    """生成实验名称"""

    dataset_name = args.data.lower()
    pred_len = args.pred_len
    seq_len = args.seq_len

    # 基础名称
    exp_name = f"{dataset_name}_{pred_len}_{seq_len}"

    # 添加模型标识
    if args.use_vq:
        exp_name += "_vq"
    else:
        exp_name += "_base"

    # 添加分类方法
    exp_name += f"_{args.classification_method}"

    # 添加类别数量
    exp_name += f"_{args.n_classes}cls"

    # 添加时间戳
    from datetime import datetime
    timestamp = datetime.now().strftime("%m%d_%H%M")
    exp_name += f"_{timestamp}"

    return exp_name


def update_config_with_experiment(config, exp_name):
    """用实验配置更新基础配置"""

    exp_config = load_experiment_config(exp_name)

    # 应用实验特定参数
    for key, value in exp_config.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return config


if __name__ == "__main__":
    # 测试配置
    print("Testing configuration system...")

    # 测试基础配置
    config = get_classification_config('ETTh1', 96)
    print(f"Basic config created for ETTh1")
    print(f"   - Dataset: {config.data}")
    print(f"   - Pred length: {config.pred_len}")
    print(f"   - N classes: {config.n_classes}")

    # 测试预定义实验
    exp_config = load_experiment_config('etth1_96')
    print(f"Experiment config loaded for etth1_96")
    print(f"   - Train epochs: {exp_config['train_epochs']}")

    # 测试实验名称生成
    exp_name = get_experiment_name(config)
    print(f"Experiment name: {exp_name}")

    print("Configuration system test completed successfully!")