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
        classification_method='quantile',  # 'quantile', 'uniform', 'kmeans'
        classification_loss_weight=1.0,
        vq_loss_weight=0.1,

        # RevIN参数
        use_rev_in=True,

        # 训练参数
        train_epochs=50,
        batch_size=32,
        learning_rate=0.0001,
        weight_decay=1e-5,
        patience=10,

        # 学习率调度
        lradj='type1',  # 'type1', 'cosine', 'step'

        # 设备参数
        use_gpu=True,
        gpu=0,
        use_multi_gpu=False,

        # 其他参数
        num_workers=0,
        embed='timeF',
        freq='h',
        checkpoints='./checkpoints/',

        # 日志参数
        log_dir='./logs/',
        print_every=100,
        save_every=10,
    )

    # 根据数据集调整参数
    if dataset_name == 'ETTh1' or dataset_name == 'ETTh2':
        config.enc_in = 7
        config.freq = 'h'
        config.n_classes = 12  # ETTh数据通常用更多类别
    elif dataset_name == 'ETTm1' or dataset_name == 'ETTm2':
        config.enc_in = 7
        config.freq = 't'
        config.n_classes = 12
    elif dataset_name == 'weather':
        config.enc_in = 21
        config.freq = 'h'
        config.n_classes = 15  # weather数据用更多类别
    else:
        config.enc_in = 7
        config.n_classes = 10

    return config


def get_experiment_name(config):
    """生成实验名称"""
    name = f"{config.model}_{config.data}_{config.pred_len}_{config.classification_method}"
    if config.use_vq:
        name += f"_vq{config.vq_vocab_size}"
    name += f"_lr{config.learning_rate}"
    return name


# 预定义的实验配置
EXPERIMENTS = {
    # ETTh1实验
    'etth1_96': {
        'dataset': 'ETTh1',
        'pred_len': 96,
        'n_classes': 12,
        'train_epochs': 50,
    },
    'etth1_336': {
        'dataset': 'ETTh1',
        'pred_len': 336,
        'n_classes': 12,
        'train_epochs': 50,
    },

    # ETTm1实验
    'ettm1_96': {
        'dataset': 'ETTm1',
        'pred_len': 96,
        'n_classes': 12,
        'train_epochs': 50,
    },
    'ettm1_336': {
        'dataset': 'ETTm1',
        'pred_len': 336,
        'n_classes': 12,
        'train_epochs': 50,
    },

    # Weather实验
    'weather_96': {
        'dataset': 'weather',
        'pred_len': 96,
        'n_classes': 15,
        'train_epochs': 50,
    },
    'weather_336': {
        'dataset': 'weather',
        'pred_len': 336,
        'n_classes': 15,
        'train_epochs': 50,
    },
}


def load_experiment_config(experiment_name):
    """加载预定义实验配置"""
    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}")

    exp_config = EXPERIMENTS[experiment_name]
    config = get_classification_config(exp_config['dataset'], exp_config['pred_len'])

    # 应用实验特定参数
    for key, value in exp_config.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return config


if __name__ == "__main__":
    # 测试配置
    print("� Testing configuration system...")

    # 测试基础配置
    config = get_classification_config('ETTh1', 96)
    print(f"✅ Basic config created for ETTh1")
    print(f"   - Dataset: {config.data}")
    print(f"   - Pred length: {config.pred_len}")
    print(f"   - N classes: {config.n_classes}")

    # 测试预定义实验
    exp_config = load_experiment_config('etth1_96')
    print(f"✅ Experiment config loaded for etth1_96")
    print(f"   - Train epochs: {exp_config.train_epochs}")

    # 测试实验名称生成
    exp_name = get_experiment_name(config)
    print(f"✅ Experiment name: {exp_name}")

    print("✅ Configuration system test completed successfully!")