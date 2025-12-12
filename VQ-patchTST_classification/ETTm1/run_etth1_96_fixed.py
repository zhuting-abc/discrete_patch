#!/usr/bin/env python3
"""
ETTm1数据集 VQ-PatchTST 分类任务训练脚本 - 修复版
预测长度: 96，使用基于数值的真实分类
"""

import os
import sys
import warnings

# 设置项目路径
project_root = 'C:\\Users\\lenovo\\Desktop\\李宏毅\\PatchTST_supervised'
sys.path.append(project_root)
sys.path.insert(0, os.path.join(project_root, 'exp'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ETTh1'))  # 引入ETTh1的修复模块
warnings.filterwarnings('ignore')

def create_etthm1_config():
    """Create ETTm1 specific configuration - FIXED VERSION"""
    from types import SimpleNamespace

    config = SimpleNamespace(
        # Model configuration
        model='PatchTST_Classifier',
        task='classification',

        # ETTm1 Data configuration
        data='ETTm1',
        root_path=os.path.join(project_root, 'dataset'),
        data_path='ETTm1.csv',
        features='M',
        target='OT',

        # Sequence parameters
        seq_len=336,
        pred_len=96,
        label_len=0,

        # ETTm1 specific architecture (15分钟数据)
        enc_in=7,  # ETTm1 has 7 features
        n_classes=12,
        d_model=128,
        n_heads=8,
        e_layers=3,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        embed='timeF',
        freq='t',  # ETTm1 uses 15-minute intervals

        # Patch parameters
        patch_len=16,
        stride=8,

        # VQ parameters
        use_vq=True,
        vq_vocab_size=512,
        vq_embedding_dim=128,
        vq_commitment_cost=0.25,
        codebook_path=os.path.join(project_root, 'codebook'),
        dataset_name='ettm1',

        # Classification parameters - 使用基于数值的真实分类
        classification_method='quantile',  # 使用分位数分类而非循环分类
        classification_loss_weight=1.0,
        vq_loss_weight=0.1,

        # Training parameters
        train_epochs=20,  # 增加训练轮数以看到效果
        batch_size=16,  # 增加batch size以获得更稳定的梯度
        learning_rate=0.0005,  # 降低学习率
        weight_decay=1e-5,
        patience=8,  # 增加耐心
        lradj='type1',

        # Device parameters
        use_gpu=True,
        gpu=0,
        use_multi_gpu=False,
        num_workers=0,

        # Additional parameters
        checkpoints='./checkpoints/',
        use_rev_in=True,
        log_dir='./logs/',
        des='Exp',
        timeenc=0,  # Time encoding method
    )
    return config

def main():
    """Main execution function"""
    print("=" * 60)
    print("ETTm1数据集 VQ-PatchTST 分类任务训练 - 修复版")
    print("预测长度: 96, 使用基于数值的真实分类")
    print("数据频率: 15分钟间隔")
    print("=" * 60)

    try:
        # Create ETTm1 specific configuration
        args = create_etthm1_config()

        # 验证数据集路径
        data_path = os.path.join(args.root_path, args.data_path)
        print(f"ETTm1数据集路径: {data_path}")
        if not os.path.exists(data_path):
            print(f"错误: ETTm1数据集未找到于 {data_path}")
            return
        print("[OK] ETTm1数据集验证成功")

        # 确保logs目录存在
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.checkpoints, exist_ok=True)
        print("[OK] 日志和检查点目录已创建")

        # 导入修复版实验控制器
        from exp_code_final_fixed import Exp_Code_Classifier_Final_Fixed
        print("[OK] 成功导入修复版实验控制器")

        # Create experiment
        exp = Exp_Code_Classifier_Final_Fixed(args)
        print("[OK] 成功创建实验对象")

        # Start training
        exp_name = "ETTm1_96_FIXED_TRAINING"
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

                # 显示训练过程中的最佳指标
                best_acc = max([h.get('train_accuracy', 0) for h in history])
                best_loss = min([h.get('classification_loss', float('inf')) for h in history])
                print(f"\n最佳准确率: {best_acc:.4f}")
                print(f"最佳损失: {best_loss:.6f}")
        else:
            print("训练失败")

    except Exception as e:
        print(f"\n训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()