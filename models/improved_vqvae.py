import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class ImprovedVectorQuantizer(nn.Module):
    """
    改进的Vector Quantization层，支持多种提升激活率的技术
    """
    def __init__(self, num_embeddings: int, embedding_dim: int,
                 commitment_cost: float = 0.25,
                 entropy_weight: float = 0.01,
                 diversity_weight: float = 0.1,
                 usage_decay: float = 0.99,
                 restart_threshold: int = 50):
        super(ImprovedVectorQuantizer, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.entropy_weight = entropy_weight
        self.diversity_weight = diversity_weight
        self.usage_decay = usage_decay
        self.restart_threshold = restart_threshold

        # 初始化embeddings - 使用更好的初始化策略
        self.embeddings = nn.Parameter(
            torch.randn(num_embeddings, embedding_dim) * 0.1
        )

        # 跟踪每个条目的使用情况
        self.register_buffer('usage_count', torch.zeros(num_embeddings))
        self.register_buffer('update_count', torch.zeros(num_embeddings))

    def forward(self, inputs: torch.Tensor, training: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            inputs: 输入张量 (batch_size, sequence_length, embedding_dim)
            training: 是否在训练模式

        Returns:
            vq_loss: VQ损失
            quantized: 量化后的张量
            perplexity: 困惑度
            encodings: 独热编码
        """
        # 展平输入
        input_shape = inputs.shape
        flat_inputs = inputs.reshape(-1, self.embedding_dim)

        # 计算距离
        distances = torch.sum(flat_inputs ** 2, dim=1, keepdim=True) + \
                   torch.sum(self.embeddings ** 2, dim=1) - \
                   2 * torch.matmul(flat_inputs, self.embeddings.t())

        # 获取最近的嵌入
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)

        # 创建one-hot编码
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # 量化
        quantized = torch.matmul(encodings, self.embeddings)
        quantized = quantized.reshape(input_shape)

        # 基本VQ损失
        e_latent_loss = F.mse_loss(quantized, inputs.detach())
        q_latent_loss = F.mse_loss(quantized.detach(), inputs)
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # 计算熵损失
        if training:
            # 使用概率分布计算熵
            avg_encodings = torch.mean(encodings, dim=0)  # (num_embeddings,)
            entropy_loss = -torch.sum(avg_encodings * torch.log(avg_encodings + 1e-10))

            # 多样性损失 - 鼓励使用不同的嵌入
            diversity_loss = torch.sum(torch.abs(avg_encodings - 1.0 / self.num_embeddings))
            entropy_loss = self.entropy_weight * entropy_loss + self.diversity_weight * diversity_loss
        else:
            entropy_loss = torch.tensor(0.0, device=inputs.device)

        # 直通估计器
        quantized = inputs + (quantized - inputs).detach()

        # 更新使用统计
        if training:
            with torch.no_grad():
                unique_indices, counts = torch.unique(encoding_indices.squeeze(), return_counts=True)
                self.usage_count.mul_(self.usage_decay).add_(torch.zeros_like(self.usage_count))
                self.usage_count[unique_indices] += counts.float()
                self.update_count[unique_indices] += 1

                # 重新初始化很少使用的嵌入
                rarely_used = self.update_count > 0
                rarely_used = rarely_used & (self.usage_count / self.update_count < 0.01)
                rarely_used = rarely_used & (self.update_count > self.restart_threshold)

                if rarely_used.any():
                    with torch.no_grad():
                        # 使用随机值重新初始化
                        self.embeddings[rarely_used] = torch.randn_like(self.embeddings[rarely_used]) * 0.1
                        self.usage_count[rarely_used] = 0
                        self.update_count[rarely_used] = 0

        # 计算困惑度
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return vq_loss, quantized, perplexity, encodings

    def get_usage_stats(self):
        """获取使用统计"""
        total_usage = torch.sum(self.usage_count)
        if total_usage > 0:
            usage_rates = self.usage_count / total_usage
        else:
            usage_rates = self.usage_count

        return {
            'usage_count': self.usage_count.cpu().numpy(),
            'usage_rates': usage_rates.cpu().numpy(),
            'total_usage': total_usage.item(),
            'active_count': torch.sum(self.usage_count > 0).item(),
            'activation_rate': torch.sum(self.usage_count > 0).item() / self.num_embeddings
        }

    def get_codebook(self):
        """获取码本"""
        return self.embeddings.data

    def get_codebook_size(self):
        """获取码本大小"""
        return self.num_embeddings