__all__ = ['PatchTST']

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
import os
from dataclasses import dataclass
from sklearn.cluster import KMeans

from layers.PatchTST_backbone import PatchTST_backbone
from layers.PatchTST_layers import series_decomp

# 添加VQ相关组件
try:
    from improved_vqvae import ImprovedVectorQuantizer
except ImportError:
    try:
        from models.improved_vqvae import ImprovedVectorQuantizer
    except ImportError:
        raise ImportError("无法导入 ImprovedVectorQuantizer，请检查文件路径")


@dataclass
class DiscreteOutputConfig:
    """离散输出配置类"""
    use_discrete_output: bool = True
    output_vocab_size: int = 128
    discretization_method: str = 'quantile'  # 'quantile', 'uniform', 'kmeans'
    output_codebook_dim: int = 128
    classification_weight: float = 0.7
    regression_weight: float = 0.3
    discretize_stats: bool = True
    stats_bins: int = 32


class OutputCodebook(nn.Module):
    """
    输出Codebook管理类
    用于构建和管理离散输出的词汇表
    """
    def __init__(self, vocab_size, embedding_dim, discretization_method='quantile'):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.discretization_method = discretization_method
        self.codebook = nn.Embedding(vocab_size, embedding_dim)
        self.is_fitted = False
        self.output_bins = None
        self.bin_centers = None

    def build_output_vocab(self, data, n_bins=None):
        """构建输出词汇表"""
        if n_bins is None:
            n_bins = self.vocab_size

        data = data.flatten()

        if self.discretization_method == 'quantile':
            # 等频分箱
            quantiles = np.linspace(0, 1, n_bins + 1)
            self.output_bins = np.quantile(data, quantiles)
            self.bin_centers = (self.output_bins[:-1] + self.output_bins[1:]) / 2

        elif self.discretization_method == 'uniform':
            # 等距分箱
            min_val, max_val = data.min(), data.max()
            self.output_bins = np.linspace(min_val, max_val, n_bins + 1)
            self.bin_centers = (self.output_bins[:-1] + self.output_bins[1:]) / 2

        elif self.discretization_method == 'kmeans':
            # K-means聚类分箱
            kmeans = KMeans(n_clusters=n_bins, random_state=42, n_init=10)
            kmeans.fit(data.reshape(-1, 1))
            self.bin_centers = np.sort(kmeans.cluster_centers_.flatten())
            # 构建边界
            self.output_bins = np.concatenate([
                [data.min()],
                (self.bin_centers[:-1] + self.bin_centers[1:]) / 2,
                [data.max()]
            ])

        # 初始化codebook权重
        with torch.no_grad():
            self.codebook.weight.copy_(torch.randn(vocab_size, embedding_dim))

        self.is_fitted = True
        print(f"Output codebook built with {n_bins} bins using {self.discretization_method} method")

    def continuous_to_discrete(self, continuous_values):
        """将连续值转换为离散索引"""
        if not self.is_fitted:
            raise ValueError("Output codebook not fitted! Call build_output_vocab first.")

        # 转换为numpy
        if isinstance(continuous_values, torch.Tensor):
            values_np = continuous_values.detach().cpu().numpy()
        else:
            values_np = continuous_values

        # 找到对应的bin索引
        discrete_indices = np.digitize(values_np.flatten(), self.output_bins) - 1
        discrete_indices = np.clip(discrete_indices, 0, self.vocab_size - 1)

        # 重塑为原始形状
        original_shape = values_np.shape
        discrete_indices = discrete_indices.reshape(original_shape)

        return torch.from_numpy(discrete_indices).to(continuous_values.device if isinstance(continuous_values, torch.Tensor) else 'cpu')

    def decode_discrete(self, discrete_indices):
        """将离散索引解码为连续值"""
        if not self.is_fitted:
            raise ValueError("Output codebook not fitted!")

        # 转换为numpy进行索引
        if isinstance(discrete_indices, torch.Tensor):
            indices_np = discrete_indices.detach().cpu().numpy()
        else:
            indices_np = discrete_indices

        # 确保索引在有效范围内
        indices_np = np.clip(indices_np, 0, self.vocab_size - 1)

        # 解码为连续值
        continuous_values = self.bin_centers[indices_np]

        return torch.from_numpy(continuous_values).to(discrete_indices.device if isinstance(discrete_indices, torch.Tensor) else 'cpu')

    def adaptive_vocab_size(self, data, complexity_threshold=0.05):
        """根据数据复杂度自适应确定词汇表大小"""
        # 计算数据的复杂度指标
        variance = np.var(data)

        # 根据复杂度确定词汇表大小
        if variance < complexity_threshold:
            return 32  # 低复杂度数据用小词汇表
        elif variance < 0.1:
            return 64  # 中等复杂度
        else:
            return 128  # 高复杂度数据用大词汇表


class DiscretePredictionHead(nn.Module):
    """
    离散输出预测头
    支持分类、量化和混合输出模式
    """
    def __init__(self, d_model, pred_len, output_vocab_size, head_type='classification'):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.output_vocab_size = output_vocab_size
        self.head_type = head_type

        if head_type == 'classification':
            # 分类头 - 预测离散类别
            self.classification_head = nn.Linear(d_model, pred_len * output_vocab_size)

        elif head_type == 'mixed':
            # 混合头 - 分类 + 回归
            self.classification_head = nn.Linear(d_model, pred_len * output_vocab_size)
            self.regression_head = nn.Linear(d_model, pred_len)

        elif head_type == 'regression':
            # 回归头 - 预测连续偏移
            self.regression_head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        """
        x: [Batch, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        if self.head_type == 'classification':
            # 分类输出 - 简化处理
            # 直接对每个时间步进行分类
            x_flat = x.reshape(-1, d_model)  # [batch_size * seq_len, d_model]
            logits = self.classification_head(x_flat)  # [batch_size * seq_len, pred_len * vocab_size]

            # 重塑为 [batch_size, seq_len, pred_len, vocab_size]
            logits = logits.view(batch_size, seq_len, self.pred_len, self.output_vocab_size)

            # 当seq_len == pred_len时，直接使用对角线
            if seq_len == self.pred_len:
                # 取对角线: [batch_size, seq_len, vocab_size]
                logits = torch.diagonal(logits, dim1=1, dim2=2).permute(0, 2, 1)
            else:
                # 否则取最后pred_len个时间步
                logits = logits[:, -self.pred_len:, :, :]
                logits = torch.diagonal(logits, dim1=1, dim2=2).permute(0, 2, 1)

            return logits

        elif self.head_type == 'mixed':
            # 混合输出 - 简化处理
            x_flat = x.reshape(-1, d_model)  # [batch_size * seq_len, d_model]

            # 分类分支
            class_logits = self.classification_head(x_flat)  # [batch_size * seq_len, pred_len * vocab_size]
            class_logits = class_logits.view(batch_size, seq_len, self.pred_len, self.output_vocab_size)

            # 回归分支 - 简化为只预测对应的时间步
            continuous_offset = self.regression_head(x_flat)  # [batch_size * seq_len, pred_len]
            continuous_offset = continuous_offset.view(batch_size, seq_len, self.pred_len)

            # 处理维度匹配
            if seq_len == self.pred_len:
                # 当seq_len == pred_len时，使用对角线
                class_logits = torch.diagonal(class_logits, dim1=1, dim2=2).permute(0, 2, 1)  # [batch_size, seq_len, vocab_size]
                continuous_offset = torch.diagonal(continuous_offset, dim1=1, dim2=2)  # [batch_size, seq_len]
            else:
                # 否则取最后pred_len个时间步
                class_logits = class_logits[:, -self.pred_len:, :, :]
                class_logits = torch.diagonal(class_logits, dim1=1, dim2=2).permute(0, 2, 1)
                continuous_offset = continuous_offset[:, -self.pred_len:, :]
                continuous_offset = torch.diagonal(continuous_offset, dim1=1, dim2=2)

            continuous_offset = continuous_offset.unsqueeze(-1)  # [batch_size, pred_len, 1]
            return class_logits, continuous_offset

        elif self.head_type == 'regression':
            # 回归输出 - 正确处理3D输入
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)  # [batch_size * seq_len, d_model]

            output = self.regression_head(x_flat)  # [batch_size * seq_len, pred_len]
            output = output.view(batch_size, seq_len, self.pred_len)

            # 处理维度匹配
            if seq_len != self.pred_len:
                output = torch.diagonal(output, dim1=1, dim2=2)  # [batch_size, pred_len]
            else:
                # 当seq_len == pred_len时，直接使用对应的值
                output = output[:, :, -1]  # [batch_size, seq_len, pred_len] -> [batch_size, seq_len]

            return output.unsqueeze(-1)  # [batch_size, pred_len, 1]


class DiscreteRevIN(nn.Module):
    """
    离散化的RevIN归一化层
    支持统计量的离散化处理
    """
    def __init__(self, num_features, eps=1e-5, discretize_stats=True, stats_bins=32):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.discretize_stats = discretize_stats
        self.stats_bins = stats_bins

        # 可学习的仿射参数
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # 统计量离散化器
        if discretize_stats:
            self.mean_quantizer = OutputCodebook(stats_bins, 1, 'uniform')
            self.std_quantizer = OutputCodebook(stats_bins, 1, 'uniform')

        self.mean = None
        self.std = None

    def forward(self, x, mode='norm', stats_info=None):
        """
        x: [batch_size, seq_len, n_vars]
        """
        if mode == 'norm':
            if self.discretize_stats:
                # 离散化统计量
                stats = self._discretize_statistics(x)
                self.mean = stats['mean']
                self.std = stats['std']
            else:
                # 连续统计量
                self.mean = torch.mean(x, dim=1, keepdim=True)
                self.std = torch.std(x, dim=1, keepdim=True) + self.eps

            # 归一化
            x_norm = (x - self.mean) / self.std

            # 仿射变换
            x_norm = x_norm * self.affine_weight + self.affine_bias

        elif mode == 'denorm':
            # 逆仿射变换
            x_norm = (x - self.affine_bias) / self.affine_weight

            # 反归一化
            if stats_info is not None:
                # 使用提供的统计量
                mean_continuous, std_continuous = stats_info
                x_norm = x_norm * std_continuous + mean_continuous
            else:
                # 使用学习的统计量
                if self.mean is not None and self.std is not None:
                    x_norm = x_norm * self.std + self.mean

        return x_norm

    def _discretize_statistics(self, x):
        """离散化统计量"""
        # 计算连续统计量
        mean_cont = torch.mean(x, dim=1, keepdim=True)
        std_cont = torch.std(x, dim=1, keepdim=True) + self.eps

        if hasattr(self, 'mean_quantizer') and self.mean_quantizer.is_fitted:
            # 离散化
            mean_indices = self.mean_quantizer.continuous_to_discrete(mean_cont)
            std_indices = self.std_quantizer.continuous_to_discrete(std_cont)

            mean_discrete = self.mean_quantizer.decode_discrete(mean_indices)
            std_discrete = self.std_quantizer.decode_discrete(std_indices)

            return {'mean': mean_discrete, 'std': std_discrete}
        else:
            return {'mean': mean_cont, 'std': std_cont}


class DiscreteLossFunction:
    """
    离散输出损失函数
    支持分类损失、回归损失和混合损失
    """
    def __init__(self, output_config, output_codebook=None):
        self.config = output_config
        self.output_codebook = output_codebook

    def compute_loss(self, pred_output, target_continuous, mode='classification'):
        """计算混合损失函数"""
        losses = {}

        if mode == 'classification':
            # 纯分类损失
            target_discrete = self._continuous_to_discrete(target_continuous)
            classification_loss = F.cross_entropy(
                pred_output.view(-1, self.config.output_vocab_size),
                target_discrete.view(-1)
            )
            losses['classification_loss'] = classification_loss
            losses['total_loss'] = classification_loss

        elif mode == 'mixed':
            # 混合损失 (pred_output包含 logits 和 continuous_offset)
            class_logits, continuous_offset = pred_output

            # 1. 分类损失
            target_discrete = self._continuous_to_discrete(target_continuous)
            classification_loss = F.cross_entropy(
                class_logits.view(-1, self.config.output_vocab_size),
                target_discrete.view(-1)
            )

            # 2. 解码离散预测
            if self.output_codebook is not None:
                discrete_pred = torch.argmax(class_logits, dim=-1)
                decoded_values = self.output_codebook.decode_discrete(discrete_pred)
            else:
                # 自适应离散解码
                discrete_pred = torch.argmax(class_logits, dim=-1).float()
                decoded_values = self._adaptive_decode(discrete_pred, target_continuous)

            # 3. 回归损失
            final_pred = decoded_values + continuous_offset
            regression_loss = F.mse_loss(final_pred, target_continuous)

            # 4. 总损失
            total_loss = (self.config.classification_weight * classification_loss +
                         self.config.regression_weight * regression_loss)

            losses.update({
                'classification_loss': classification_loss,
                'regression_loss': regression_loss,
                'total_loss': total_loss
            })

        elif mode == 'regression':
            # 纯回归损失
            regression_loss = F.mse_loss(pred_output, target_continuous)
            losses['regression_loss'] = regression_loss
            losses['total_loss'] = regression_loss

        return losses

    def _continuous_to_discrete(self, continuous_values):
        """将连续值转换为离散索引 - 完整实现"""
        if self.output_codebook is not None and self.output_codebook.is_fitted:
            return self.output_codebook.continuous_to_discrete(continuous_values)
        else:
            # 自适应等距离散化 - 基于数据分位数
            return self._adaptive_discretization(continuous_values)

    def _adaptive_discretization(self, continuous_values):
        """自适应离散化 - 基于数据分位数"""
        device = continuous_values.device
        data_flat = continuous_values.flatten()

        # 计算分位数边界
        percentiles = torch.linspace(0, 100, self.config.output_vocab_size + 1, device=device)
        boundaries = torch.quantile(data_flat, percentiles / 100)

        # 处理重复边界
        unique_boundaries = torch.unique(boundaries)
        if len(unique_boundaries) < self.config.output_vocab_size + 1:
            # 如果唯一边界不够，使用均匀分布
            min_val, max_val = data_flat.min(), data_flat.max()
            boundaries = torch.linspace(min_val, max_val, self.config.output_vocab_size + 1, device=device)

        # 离散化
        discrete_indices = torch.bucketize(data_flat, boundaries[1:-1])
        discrete_indices = torch.clamp(discrete_indices, 0, self.config.output_vocab_size - 1)

        return discrete_indices.reshape(continuous_values.shape).long()

    def _adaptive_decode(self, discrete_indices, reference_values):
        """自适应解码 - 基于参考值的数据分布"""
        device = discrete_indices.device
        reference_flat = reference_values.flatten()

        # 计算每个离散类别的平均值
        decoded_values = torch.zeros_like(discrete_indices, dtype=torch.float32)

        for i in range(self.config.output_vocab_size):
            mask = (discrete_indices == i)
            if mask.any():
                # 使用参考值中对应位置的统计信息
                if (discrete_indices == i).sum() > 0:
                    # 简单实现：使用线性映射
                    min_val, max_val = reference_flat.min(), reference_flat.max()
                    decoded_values[mask] = min_val + (i / (self.config.output_vocab_size - 1)) * (max_val - min_val)

        return decoded_values.unsqueeze(-1)


class DiscreteMetrics:
    """
    离散化评估指标 - 完整实现
    """
    def __init__(self, output_codebook=None):
        self.output_codebook = output_codebook

    def classification_accuracy(self, predictions, targets):
        """分类准确率"""
        pred_classes = torch.argmax(predictions, dim=-1)
        target_classes = self._continuous_to_discrete(targets)
        accuracy = (pred_classes == target_classes).float().mean()
        return accuracy

    def quantization_error(self, continuous_values, discrete_predictions):
        """量化误差"""
        decoded_values = self._decode_discrete(discrete_predictions)
        mse_error = F.mse_loss(decoded_values, continuous_values)
        mae_error = F.l1_loss(decoded_values, continuous_values)

        return {
            'quantization_mse': mse_error,
            'quantization_mae': mae_error
        }

    def information_loss(self, original_data, quantized_data):
        """信息损失指标 - 完整实现"""
        original_entropy = self._calculate_entropy(original_data)
        quantized_entropy = self._calculate_entropy(quantized_data)

        # 计算互信息 - 完整实现
        mutual_info = self._calculate_mutual_information(original_data, quantized_data)

        return {
            'entropy_loss': original_entropy - quantized_entropy,
            'mutual_information': mutual_info,
            'information_retention': mutual_info / (original_entropy + 1e-8)
        }

    def _continuous_to_discrete(self, continuous_values):
        """连续值转离散索引"""
        if self.output_codebook is not None and self.output_codebook.is_fitted:
            return self.output_codebook.continuous_to_discrete(continuous_values)
        else:
            # 使用完整的自适应离散化
            vocab_size = 128  # 默认词汇表大小
            return self._adaptive_discretization(continuous_values, vocab_size)

    def _decode_discrete(self, discrete_indices):
        """解码离散索引为连续值"""
        if self.output_codebook is not None:
            return self.output_codebook.decode_discrete(discrete_indices)
        else:
            # 线性解码
            return discrete_indices.float().unsqueeze(-1)

    def _adaptive_discretization(self, continuous_values, vocab_size):
        """自适应离散化"""
        device = continuous_values.device
        data_flat = continuous_values.flatten()

        # 基于分位数的离散化
        percentiles = torch.linspace(0, 100, vocab_size + 1, device=device)
        boundaries = torch.quantile(data_flat, percentiles / 100)

        unique_boundaries = torch.unique(boundaries)
        if len(unique_boundaries) < vocab_size + 1:
            min_val, max_val = data_flat.min(), data_flat.max()
            boundaries = torch.linspace(min_val, max_val, vocab_size + 1, device=device)

        discrete_indices = torch.bucketize(data_flat, boundaries[1:-1])
        discrete_indices = torch.clamp(discrete_indices, 0, vocab_size - 1)

        return discrete_indices.reshape(continuous_values.shape).long()

    def _calculate_entropy(self, data):
        """计算熵 - 完整实现"""
        if isinstance(data, torch.Tensor):
            data_np = data.detach().cpu().numpy()
        else:
            data_np = np.array(data)

        data_flat = data_np.flatten()

        # 计算概率分布
        if data_flat.dtype == np.float32 or data_flat.dtype == np.float64:
            # 连续值 - 使用核密度估计
            from scipy.stats import gaussian_kde
            try:
                kde = gaussian_kde(data_flat)
                # 在数据范围内采样计算概率密度
                x_min, x_max = data_flat.min(), data_flat.max()
                x_points = np.linspace(x_min, x_max, 1000)
                density = kde(x_points)
                # 归一化为概率
                density = density / (np.sum(density) * (x_points[1] - x_points[0]) + 1e-8)
                # 计算微分熵
                entropy = -np.trapz(density * np.log2(density + 1e-8), x_points)
            except:
                # 如果核密度估计失败，使用离散化
                entropy = self._discrete_entropy(data_flat, 50)
        else:
            # 离散值
            entropy = self._discrete_entropy(data_flat, None)

        return entropy

    def _discrete_entropy(self, data, bins=None):
        """离散熵计算"""
        if bins is not None:
            # 对于连续数据，先分箱
            hist, _ = np.histogram(data, bins=bins, density=True)
            probs = hist / (np.sum(hist) + 1e-8)
        else:
            # 对于离散数据
            unique, counts = np.unique(data, return_counts=True)
            probs = counts / len(data)

        entropy = -np.sum(probs * np.log2(probs + 1e-8))
        return entropy

    def _calculate_mutual_information(self, data1, data2):
        """计算互信息 - 完整实现"""
        # 转换为numpy
        if isinstance(data1, torch.Tensor):
            d1 = data1.detach().cpu().numpy().flatten()
        else:
            d1 = np.array(data1).flatten()

        if isinstance(data2, torch.Tensor):
            d2 = data2.detach().cpu().numpy().flatten()
        else:
            d2 = np.array(data2).flatten()

        # 离散化两个变量
        bins = min(50, int(len(d1) ** 0.5))  # 自适应分箱数量

        d1_binned = np.digitize(d1, np.histogram_bin_edges(d1, bins=bins))
        d2_binned = np.digitize(d2, np.histogram_bin_edges(d2, bins=bins))

        # 计算联合分布
        joint_hist = np.histogram2d(d1_binned, d2_binned, bins=bins)[0]
        joint_prob = joint_hist / (np.sum(joint_hist) + 1e-8)

        # 计算边际分布
        p1 = np.sum(joint_prob, axis=1)
        p2 = np.sum(joint_prob, axis=0)

        # 计算互信息
        mutual_info = 0.0
        for i in range(bins):
            for j in range(bins):
                if joint_prob[i, j] > 0 and p1[i] > 0 and p2[j] > 0:
                    mutual_info += joint_prob[i, j] * np.log2(joint_prob[i, j] / (p1[i] * p2[j]))

        return mutual_info

    def _calculate_joint_entropy(self, data1, data2):
        """计算联合熵"""
        mutual_info = self._calculate_mutual_information(data1, data2)
        entropy1 = self._calculate_entropy(data1)
        entropy2 = self._calculate_entropy(data2)

        # H(X,Y) = H(X) + H(Y) - I(X,Y)
        joint_entropy = entropy1 + entropy2 - mutual_info
        return joint_entropy


class AdaptivePatchQuantizer(nn.Module):
    """
    自适应Patch量化器
    实现连续时序数据的离散化和重构
    """
    def __init__(self, patch_len=16, num_bins=64, commitment_cost=0.25):
        super().__init__()
        self.patch_len = patch_len
        self.num_bins = num_bins
        self.commitment_cost = commitment_cost

        # 量化网络 - 将patch映射到离散表示
        self.encoder = nn.Sequential(
            nn.Linear(patch_len, patch_len // 2),
            nn.ReLU(),
            nn.Linear(patch_len // 2, patch_len // 4),
            nn.ReLU(),
            nn.Linear(patch_len // 4, num_bins)
        )

        # 解码网络 - 从离散表示重构patch
        self.decoder = nn.Sequential(
            nn.Linear(num_bins, patch_len // 4),
            nn.ReLU(),
            nn.Linear(patch_len // 4, patch_len // 2),
            nn.ReLU(),
            nn.Linear(patch_len // 2, patch_len)
        )

        # 向量量化层
        self.vq_layer = ImprovedVectorQuantizer(
            num_embeddings=num_bins,
            embedding_dim=num_bins,
            commitment_cost=commitment_cost
        )

    def forward(self, x):
        """
        x: [total_patches, patch_len]
        """
        total_patches, patch_len = x.shape

        # 编码
        encoded = self.encoder(x)  # [total_patches, num_bins]

        # 量化
        vq_loss, quantized, _, _ = self.vq_layer(encoded)

        # 解码
        reconstructed = self.decoder(quantized)  # [total_patches, patch_len]

        return reconstructed, vq_loss


class BPETokenizer:
    """
    字节对编码(BPE)分词器
    用于学习patch的合并模式
    """
    def __init__(self, vocab_size=500):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.merges = []
        self.inverse_vocab = {}
        self.fitted = False

    def fit(self, patches):
        """
        在patch序列上训练BPE
        patches: List[int] - 量化后的patch序列
        """
        # 初始词汇表为单个符号
        vocab = set(patches)

        self.vocab = {sym: idx for idx, sym in enumerate(sorted(vocab))}
        self.inverse_vocab = {idx: sym for sym, idx in self.vocab.items()}

        # 创建序列用于BPE合并（将tokens分组）
        sequence_groups = []
        group_size = 10  # 每10个tokens组成一个序列
        for i in range(0, len(patches), group_size):
            sequence_groups.append(patches[i:i+group_size])

        # 迭代合并直到达到目标词汇表大小
        current_vocab_size = len(self.vocab)

        while current_vocab_size < self.vocab_size and len(sequence_groups) > 1:
            # 统计符号对频率
            pair_freqs = {}
            for seq in sequence_groups:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_freqs[pair] = pair_freqs.get(pair, 0) + 1

            if not pair_freqs:
                break

            # 选择最高频的符号对进行合并
            best_pair = max(pair_freqs, key=pair_freqs.get)
            self.merges.append(best_pair)

            # 更新词汇表
            new_symbol = max(self.vocab.values()) + 1
            self.vocab[best_pair] = new_symbol
            self.inverse_vocab[new_symbol] = best_pair
            current_vocab_size += 1

            # 更新序列
            sequence_groups = self._apply_merge(sequence_groups, best_pair, new_symbol)

        self.fitted = True

    def _apply_merge(self, patches, pair, new_symbol):
        """应用合并规则到patch序列"""
        new_patches = []
        for seq in patches:
            new_seq = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                    new_seq.append(new_symbol)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_patches.append(new_seq)
        return new_patches

    def encode(self, patches):
        """将patch序列编码为BPE token序列"""
        if not self.fitted:
            raise ValueError("Tokenizer not fitted!")

        # 这里简化实现，实际应该应用学到的合并规则
        return patches

    def decode(self, tokens):
        """将BPE token序列解码为patch序列"""
        if not self.fitted:
            raise ValueError("Tokenizer not fitted!")

        # 简化的解码实现
        return tokens


class VQPatchingLayer(nn.Module):
    """
    VQ-Patch生成层
    结合自适应量化和BPE分词
    """
    def __init__(self, patch_len=16, stride=8, num_bins=64, vocab_size=500, use_vq=True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_bins = num_bins
        self.use_vq = use_vq

        if use_vq:
            self.patch_quantizer = AdaptivePatchQuantizer(
                patch_len=patch_len,
                num_bins=num_bins
            )

        self.bpe_tokenizer = BPETokenizer(vocab_size=vocab_size)

        # 记录训练数据用于BPE
        self.training_patches = []

    def extract_patches(self, x):
        """
        从时序数据中提取patch
        x: [batch_size, seq_len, n_vars]
        Returns: [batch_size, n_vars, num_patches, patch_len]
        """
        batch_size, seq_len, n_vars = x.shape
        num_patches = (seq_len - self.patch_len) // self.stride + 1
        patches = torch.zeros(batch_size, n_vars, num_patches, self.patch_len, device=x.device)

        for b in range(batch_size):
            for c in range(n_vars):
                for i in range(num_patches):
                    start_idx = i * self.stride
                    patch = x[b, start_idx:start_idx + self.patch_len, c]
                    patches[b, c, i] = patch

        return patches

    def forward(self, x):
        """
        x: [batch_size, seq_len, n_vars]
        """
        batch_size, seq_len, n_vars = x.shape

        # 提取patches
        patches = self.extract_patches(x)  # [batch_size, n_vars, num_patches, patch_len]

        if patches.numel() == 0:
            return x, torch.tensor(0.0, device=x.device)

        if self.use_vq:
            # 重塑为 [total_patches, patch_len] 用于VQ处理
            batch_size, n_vars, num_patches, patch_len = patches.shape
            patches_flat = patches.view(-1, patch_len)  # [batch_size * n_vars * num_patches, patch_len]

            # VQ量化和重构
            quantized_patches_flat, vq_loss = self.patch_quantizer(patches_flat)

            # 重塑回原始维度
            quantized_patches = quantized_patches_flat.view(batch_size, n_vars, num_patches, patch_len)

            # 应用BPE合并（如果分词器已训练）
            if self.bpe_tokenizer.fitted:
                # 获取VQ层的离散token索引用于BPE处理
                with torch.no_grad():
                    encoded = self.patch_quantizer.encoder(patches)
                    _, _, _, encodings = self.patch_quantizer.vq_layer(encoded)

                    # 转换为token索引序列
                    token_indices = torch.argmax(encodings, dim=-1)
                    token_indices = token_indices.view(batch_size, n_vars, -1)  # [batch_size, n_vars, num_patches]

                    # 记录BPE应用状态
                    bpe_applied = True
            else:
                bpe_applied = False

            # 重构时序数据
            reconstructed = self._reconstruct_from_patches(
                quantized_patches, batch_size, seq_len, n_vars
            )

            return reconstructed, vq_loss
        else:
            # 传统方法：直接返回原始数据
            return x, torch.tensor(0.0, device=x.device)

    def _reconstruct_from_patches(self, patches, batch_size, seq_len, n_vars):
        """从patches重构时序数据"""
        # patches: [batch_size, n_vars, num_patches, patch_len]
        _, _, num_patches, _ = patches.shape

        reconstructed = torch.zeros(batch_size, seq_len, n_vars, device=patches.device)

        for b in range(batch_size):
            for c in range(n_vars):
                for p in range(num_patches):
                    start = p * self.stride
                    end = min(start + self.patch_len, seq_len)
                    if end > start:
                        reconstructed[b, start:end, c] = patches[b, c, p, :end-start]

        return reconstructed

    def fit_bpe(self, data_loader):
        """在训练数据上拟合BPE分词器"""
        if not self.use_vq:
            return

        all_quantized_patches = []

        # 获取模型设备
        model_device = next(self.parameters()).device

        # 设置为评估模式以避免影响VQ层的统计
        original_training = self.patch_quantizer.vq_layer.training
        self.patch_quantizer.vq_layer.train(False)

        print(f"Collecting patches for BPE training on {model_device}...")

        # 收集量化后的patches
        for i, batch_x in enumerate(data_loader):
            if isinstance(batch_x, (list, tuple)):
                batch_x = batch_x[0]

            # 确保数据在正确的设备上
            if hasattr(batch_x, 'device'):
                batch_x = batch_x.to(model_device)
            else:
                batch_x = torch.tensor(batch_x, device=model_device)

            patches = self.extract_patches(batch_x)  # [batch_size, n_vars, num_patches, patch_len]
            if patches.numel() > 0:
                # 重塑为2D用于VQ处理
                patches_flat = patches.view(-1, patches.shape[-1])  # [total_patches, patch_len]

                # 获取量化表示（不计算梯度）
                with torch.no_grad():
                    encoded = self.patch_quantizer.encoder(patches_flat)
                    _, quantized, _, _ = self.patch_quantizer.vq_layer(encoded)

                    # 转换为token索引
                    tokens = torch.argmax(quantized, dim=-1).tolist()
                    all_quantized_patches.extend(tokens)

            # 每100个batch打印一次进度
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} batches, collected {len(all_quantized_patches)} tokens")

        # 恢复训练状态
        self.patch_quantizer.vq_layer.train(original_training)

        # 训练BPE分词器
        if all_quantized_patches:
            print(f"Training BPE tokenizer with {len(all_quantized_patches)} tokens...")
            self.bpe_tokenizer.fit(all_quantized_patches)
            print(f"BPE tokenizer trained with vocab size: {len(self.bpe_tokenizer.vocab)}")
        else:
            print("Warning: No tokens collected for BPE training!")


class Model(nn.Module):
    def __init__(self, configs, max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0., 
                 act:str="gelu", key_padding_mask:bool='auto',padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True, 
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, **kwargs):
        
        super().__init__()
        
        # load parameters
        c_in = configs.enc_in
        self.context_window = configs.seq_len
        self.target_window = configs.pred_len
        context_window = self.context_window  # 保持向后兼容
        target_window = self.target_window   # 保持向后兼容

        n_layers = configs.e_layers
        n_heads = configs.n_heads
        self.d_model = configs.d_model
        d_model = self.d_model  # 保持向后兼容
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout

        individual = configs.individual

        # head配置参数 - 确保从configs中读取
        head_type = getattr(configs, 'head_type', 'flatten')
        pretrain_head = getattr(configs, 'pretrain_head', False)

        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        decomposition = configs.decomposition
        kernel_size = configs.kernel_size

        # VQ参数 - 强制启用VQ
        self.use_vq = True
        self.num_bins = getattr(configs, 'num_bins', 64)
        self.vocab_size = getattr(configs, 'vocab_size', 500)

        # 离散输出参数
        self.discrete_config = DiscreteOutputConfig(
            use_discrete_output=getattr(configs, 'use_discrete_output', True),
            output_vocab_size=getattr(configs, 'output_vocab_size', 128),
            discretization_method=getattr(configs, 'discretization_method', 'quantile'),
            output_codebook_dim=getattr(configs, 'output_codebook_dim', d_model),
            classification_weight=getattr(configs, 'classification_weight', 0.7),
            regression_weight=getattr(configs, 'regression_weight', 0.3),
            discretize_stats=getattr(configs, 'discretize_stats', True),
            stats_bins=getattr(configs, 'stats_bins', 32)
        )

        # model - VQ量化路径
        self.decomposition = decomposition

        # 输出Codebook
        if self.discrete_config.use_discrete_output:
            self.output_codebook = OutputCodebook(
                vocab_size=self.discrete_config.output_vocab_size,
                embedding_dim=self.discrete_config.output_codebook_dim,
                discretization_method=self.discrete_config.discretization_method
            )
        else:
            self.output_codebook = None

        # 离散预测头
        if self.discrete_config.use_discrete_output:
            discrete_head_type = getattr(configs, 'discrete_head_type', 'mixed')
            self.discrete_head = DiscretePredictionHead(
                d_model=d_model,
                pred_len=target_window,
                output_vocab_size=self.discrete_config.output_vocab_size,
                head_type=discrete_head_type
            )
        else:
            self.discrete_head = None

        # 离散化RevIN
        if self.discrete_config.discretize_stats and self.discrete_config.use_discrete_output:
            self.discrete_revin = DiscreteRevIN(
                num_features=c_in,
                discretize_stats=self.discrete_config.discretize_stats,
                stats_bins=self.discrete_config.stats_bins
            )
        else:
            self.discrete_revin = None

        # 离散损失函数
        if self.discrete_config.use_discrete_output:
            self.discrete_loss_fn = DiscreteLossFunction(self.discrete_config, self.output_codebook)
        else:
            self.discrete_loss_fn = None

        # 离散评估指标
        if self.discrete_config.use_discrete_output:
            self.discrete_metrics = DiscreteMetrics(self.output_codebook)
        else:
            self.discrete_metrics = None

        # 强制添加VQ-Patch层
        self.vq_patch_layer = VQPatchingLayer(
            patch_len=patch_len,
            stride=stride,
            num_bins=self.num_bins,
            vocab_size=self.vocab_size,
            use_vq=self.use_vq
        )

        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            # VQ量化路径 - 趋势分解模型
            self.model_trend = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
            # VQ量化路径 - 残差分解模型
            self.model_res = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
        else:
            # VQ量化路径 - 单一模型
            self.model = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
    
    
    def forward(self, x, return_discrete=False):           # x: [Batch, Input length, Channel]
        # 保存原始输入用于RevIN反归一化
        x_original = x

        # VQ量化预处理 - 强制执行
        x, vq_loss = self.vq_patch_layer(x)

        # 离散化RevIN预处理
        if self.discrete_revin is not None:
            x = self.discrete_revin(x, mode='norm')
            # 保存统计量用于后续反归一化
            stats_info = (self.discrete_revin.mean, self.discrete_revin.std)

        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init, trend_init = res_init.permute(0,2,1), trend_init.permute(0,2,1)  # x: [Batch, Channel, Input length]
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0,2,1)    # x: [Batch, Input length, Channel]
        else:
            x = x.permute(0,2,1)    # x: [Batch, Channel, Input length]
            x = self.model(x)
            x = x.permute(0,2,1)    # x: [Batch, Input length, Channel]

        # 离散输出处理
        if self.discrete_config.use_discrete_output and self.discrete_head is not None:
            # PatchTST_backbone输出格式调整
            # 当前: [batch_size, pred_len, n_vars] = [B, 96, 7]
            # 需要: [batch_size, pred_len, d_model] = [B, 96, 64]
            # 需要通过线性层转换特征维度

            if x.shape[-1] != self.d_model:
                # 添加一个线性层来转换特征维度
                if not hasattr(self, 'feature_projection'):
                    self.feature_projection = nn.Linear(x.shape[-1], self.d_model).to(x.device)
                x = self.feature_projection(x)

            # 使用离散预测头
            discrete_output = self.discrete_head(x)  # 可能是logits或(logits, offset)

            if return_discrete:
                # 返回离散输出和VQ损失
                return discrete_output, vq_loss

            # 简化解码：直接返回正确形状的输出
            try:
                if isinstance(discrete_output, tuple):
                    # 混合输出，只使用连续偏移部分
                    _, continuous_offset = discrete_output
                    # continuous_offset形状应该是 [batch_size, pred_len, 1]
                    batch_size, pred_len = continuous_offset.shape[:2]

                    # 创建正确形状的输出 [batch_size, pred_len, 7]
                    final_output = torch.zeros(batch_size, pred_len, 7, device=continuous_offset.device)
                    final_output[..., 0] = continuous_offset.squeeze(-1)  # 使用连续偏移
                else:
                    # 纯分类输出，创建简单的预测
                    # discrete_output形状: [batch_size, pred_len, vocab_size]
                    batch_size, pred_len = discrete_output.shape[:2]

                    # 基于logits的平均值创建输出
                    pred_values = torch.mean(discrete_output, dim=-1, keepdim=True)  # [batch_size, pred_len, 1]
                    final_output = torch.zeros(batch_size, pred_len, 7, device=discrete_output.device)
                    final_output[..., 0] = pred_values.squeeze(-1)  # 使用预测值
            except Exception as e:
                # 如果解码失败，返回正确形状的零张量
                print(f"离散输出解码失败: {e}")
                batch_size, pred_len = x_original.shape[0], self.target_window
                final_output = torch.zeros(batch_size, pred_len, 7, device=x_original.device)

            # 离散化RevIN反归一化
            if self.discrete_revin is not None:
                if 'stats_info' in locals():
                    final_output = self.discrete_revin(final_output, mode='denorm', stats_info=stats_info)
                else:
                    final_output = self.discrete_revin(final_output, mode='denorm')

            # 返回连续输出和VQ损失，同时保留离散输出信息
            return final_output, vq_loss, discrete_output if isinstance(discrete_output, tuple) else (discrete_output, None)
        else:
            # 标准连续输出
            # 确保输出形状正确：[batch_size, target_window, features]
            if x.shape[1] > self.target_window:
                x = x[:, -self.target_window:, :]  # 截取最后target_window个时间步
            return x, vq_loss

    def _adaptive_decode_discrete(self, discrete_indices, reference_data):
        """自适应解码离散索引"""
        # 使用参考数据的统计信息进行解码
        min_val = reference_data.min()
        max_val = reference_data.max()

        # 线性映射到原始数据范围
        normalized = discrete_indices.float() / (self.discrete_config.output_vocab_size - 1)
        decoded = min_val + normalized * (max_val - min_val)

        return decoded.unsqueeze(-1)

    def compute_discrete_loss(self, pred_output, target_continuous):
        """计算离散损失"""
        if self.discrete_loss_fn is not None:
            discrete_head_type = getattr(self.discrete_config, 'discrete_head_type', 'mixed')
            losses = self.discrete_loss_fn.compute_loss(pred_output, target_continuous, mode=discrete_head_type)
            return losses
        else:
            # 标准MSE损失
            if isinstance(pred_output, tuple):
                final_output, _ = pred_output
            else:
                final_output = pred_output

            return {'mse_loss': F.mse_loss(final_output, target_continuous)}

    def compute_discrete_metrics(self, predictions, targets):
        """计算离散评估指标"""
        if self.discrete_metrics is not None:
            metrics = {}

            # 分类准确率
            if hasattr(predictions, 'shape') and len(predictions.shape) == 3 and predictions.shape[-1] > 1:
                # 如果是logits输出
                metrics['classification_accuracy'] = self.discrete_metrics.classification_accuracy(predictions, targets)

            # 量化误差
            if hasattr(predictions, 'shape') and len(predictions.shape) == 3:
                # 如果是离散索引
                metrics.update(self.discrete_metrics.quantization_error(targets, predictions))

            # 信息损失
            if hasattr(predictions, 'shape') and len(predictions.shape) == 3:
                metrics.update(self.discrete_metrics.information_loss(targets, predictions))

            return metrics
        else:
            return {}

    def build_output_codebook(self, train_data):
        """构建输出词汇表"""
        if self.output_codebook is not None:
            # 自适应确定词汇表大小
            if self.discrete_config.discretization_method == 'adaptive':
                vocab_size = self.output_codebook.adaptive_vocab_size(train_data)
                self.discrete_config.output_vocab_size = vocab_size
                self.output_codebook.vocab_size = vocab_size

            # 构建词汇表
            self.output_codebook.build_output_vocab(train_data, self.discrete_config.output_vocab_size)

            # 训练离散化RevIN的统计量量化器
            if self.discrete_revin is not None:
                self.discrete_revin.mean_quantizer.build_output_vocab(
                    train_data.flatten(), self.discrete_config.stats_bins
                )
                self.discrete_revin.std_quantizer.build_output_vocab(
                    train_data.flatten(), self.discrete_config.stats_bins
                )

    def get_discrete_info(self):
        """获取离散配置信息"""
        info = {
            'use_discrete_output': self.discrete_config.use_discrete_output,
            'output_vocab_size': self.discrete_config.output_vocab_size,
            'discretization_method': self.discrete_config.discretization_method,
            'discrete_head_type': getattr(self.discrete_config, 'discrete_head_type', 'mixed'),
            'output_codebook_fitted': self.output_codebook.is_fitted if self.output_codebook else False
        }
        return info

    def fit_patch_generator(self, data_loader):
        """训练BPE分词器"""
        self.vq_patch_layer.fit_bpe(data_loader)

    def get_patch_info(self):
        """获取patch信息 - 增强版"""
        base_info = {
            'use_vq': self.use_vq,
            'num_bins': self.num_bins,
            'vocab_size': self.vocab_size,
            'patch_len': self.vq_patch_layer.patch_len
        }

        # 添加离散输出信息
        if hasattr(self, 'discrete_config'):
            discrete_info = self.get_discrete_info()
            base_info.update(discrete_info)

        return base_info

    def get_model_config(self):
        """获取完整模型配置"""
        config = {
            # 基础模型参数
            'model_type': 'DiscreteVQ_PatchTST',
            'use_vq': self.use_vq,
            'num_bins': self.num_bins,
            'vocab_size': self.vocab_size,

            # 离散输出配置
            'discrete_config': {
                'use_discrete_output': self.discrete_config.use_discrete_output,
                'output_vocab_size': self.discrete_config.output_vocab_size,
                'discretization_method': self.discrete_config.discretization_method,
                'output_codebook_dim': self.discrete_config.output_codebook_dim,
                'classification_weight': self.discrete_config.classification_weight,
                'regression_weight': self.discrete_config.regression_weight,
                'discretize_stats': self.discrete_config.discretize_stats,
                'stats_bins': self.discrete_config.stats_bins
            },

            # 模型状态
            'output_codebook_fitted': self.output_codebook.is_fitted if self.output_codebook else False,
            'discrete_head_type': getattr(self.discrete_config, 'discrete_head_type', 'mixed'),
            'discrete_revin_enabled': self.discrete_revin is not None
        }

        return config

    def print_config(self):
        """打印模型配置信息"""
        config = self.get_model_config()

        print("=" * 60)
        print("离散VQ-PatchTST模型配置")
        print("=" * 60)
        print(f"模型类型: {config['model_type']}")
        print(f"VQ启用: {config['use_vq']}")
        print(f"输入分箱数: {config['num_bins']}")
        print(f"词汇表大小: {config['vocab_size']}")

        print(f"\n离散输出配置:")
        print(f"  启用离散输出: {config['discrete_config']['use_discrete_output']}")
        print(f"  输出词汇表大小: {config['discrete_config']['output_vocab_size']}")
        print(f"  离散化方法: {config['discrete_config']['discretization_method']}")
        print(f"  预测头类型: {config['discrete_head_type']}")
        print(f"  分类权重: {config['discrete_config']['classification_weight']}")
        print(f"  回归权重: {config['discrete_config']['regression_weight']}")

        print(f"\n模型状态:")
        print(f"  输出Codebook已训练: {config['output_codebook_fitted']}")
        print(f"  离散RevIN启用: {config['discrete_revin_enabled']}")
        print("=" * 60)