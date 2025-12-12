#!/usr/bin/env python3
"""
weather数据集 VQ-PatchTST 分类任务训练脚本
预测长度96，使用真实损失计算
学习率: 0.00005，添加梯度裁剪防止梯度爆炸
"""

import os
import sys
import warnings

# 设置项目路径 - 修复为服务器路径
project_root = '/share/users/rgzndrone/testzhuting/PatchTST_supervised/PatchTST_supervised/PatchTST_supervised'
sys.path.append(project_root)
sys.path.insert(0, os.path.join(project_root, 'exp'))
warnings.filterwarnings('ignore')

def create_weather_config():
    """Create weather specific configuration"""
    from types import SimpleNamespace

    config = SimpleNamespace(
        # Model configuration
        model='PatchTST_Classifier',
        task='classification',

        # ETTh1 Data configuration
        data='weather',
        root_path=os.path.join(project_root, 'dataset'),
        data_path='weather.csv',
        features='M',
        target='OT',

        # Sequence parameters
        seq_len=336,
        pred_len=96,
        label_len=0,

        # ETTh1 specific architecture
        enc_in=21,  # weather has 21 features
        n_classes=12,
        d_model=256,
        n_heads=8,
        e_layers=3,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        embed='timeF',
        freq='h',

        # Patch parameters
        patch_len=16,
        stride=8,

        # VQ parameters
        use_vq=True,
        vq_vocab_size=512,
        vq_embedding_dim=128,
        vq_commitment_cost=0.1,
        codebook_path=os.path.join(project_root, 'codebook'),
        dataset_name='etth1',
        pretrained_vq_path=os.path.join(project_root, 'codebook', 'vqvae_best.pt'),  # 指向vqvae_best.pt

        # Classification parameters
        classification_method='cyclic',  # 使用修复后的循环分类
        classification_loss_weight=1.0,
        vq_loss_weight=0.02,

        # Training parameters
        train_epochs=100,  # 测试用10轮
        batch_size=8,  # 提升训练速度，适中batch size
        learning_rate=0.00005,  # 学习率从0.000008提高到0.0001
        weight_decay=1e-5,
        patience=10,
        lradj='type1',

        # 梯度裁剪参数
        grad_clip=1.0,  # 梯度裁剪阈值，防止梯度爆炸

        # Device parameters
        use_gpu=True,
        gpu=0,
        use_multi_gpu=False,
        num_workers=0,

        # Additional parameters
        checkpoints='./checkpoints/',
        use_rev_in=True,
        log_dir='./logs/',
        des='Exp'
    )
    return config

def main():
    """Main execution function"""
    print("=" * 60)
    print("weather数据集 VQ-PatchTST 分类任务训练")
    print("预测长度: 96, 真实损失计算")
    print("学习率: 0.00005, 梯度裁剪: 1.0")
    print("=" * 60)

    try:
        # Create weather specific configuration
        args = create_weather_config()

        # 验证数据集路径
        data_path = os.path.join(args.root_path, args.data_path)
        print(f"weather数据集路径: {data_path}")
        if not os.path.exists(data_path):
            print(f"错误: weather数据集未找到于 {data_path}")
            return
        print("[OK] weather数据集验证成功")

        # 导入实验控制器
        from exp_code_final import Exp_Code_Classifier_Final
        print("[OK] 成功导入实验控制器")

        # Create experiment
        exp = Exp_Code_Classifier_Final(args)
        print("[OK] 成功创建实验对象")

        # Start training
        exp_name = "weather_96_REAL_TRAINING_lr0001"
        print(f"开始训练: {exp_name}")
        model, history = exp.train(exp_name)

        if model is not None and history is not None:
            print("\n" + "=" * 60)
            print("训练完成!")
            
            # 显示最终结果
            if len(history) > 0:
                final_metrics = history[-1]
                print("\n最终训练指标:")
                for key, value in final_metrics.items():
                    if any(metric in key for metric in ['accuracy', 'loss', 'mse', 'mae', 'rmse', 'rse']):
                        if 'mse' in key or 'mae' in key or 'rmse' in key or 'rse' in key:
                            print(f"  {key}: {value:.6f}")
                        else:
                            print(f"  {key}: {value:.4f}")
        else:
            print("训练失败")

    except Exception as e:
        print(f"\n训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
