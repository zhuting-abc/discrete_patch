#!/usr/bin/env python3
"""
PatchTST Backbone for VQ-based Classification Task
支持VQ量化的PatchTST主干网络实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Callable, Optional, Tuple, Dict


class PatchEmbedding(nn.Module):
    """Patch嵌入层"""

    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int = 0):
        super().__init__()

        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        # Patch投影
        self.patch_projection = nn.Linear(patch_len, d_model)

        # 如果需要填充
        self.padding = padding
        if padding > 0:
            self.pad_layer = nn.ReplicationPad1d((0, padding))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, n_vars, seq_len]
        Returns:
            patches: [batch_size * n_vars, num_patches, d_model]
        """
        batch_size, n_vars, seq_len = x.shape

        # 填充（如果需要）
        if self.padding > 0:
            x = self.pad_layer(x)

        # 提取patches
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # patches: [batch_size, n_vars, num_patches, patch_len]

        # 投影到d_model
        patches = self.patch_projection(patches)
        # patches: [batch_size, n_vars, num_patches, d_model]

        # 重塑为 [batch_size * n_vars, num_patches, d_model]
        batch_size, n_vars, num_patches, d_model = patches.shape
        patches = patches.reshape(batch_size * n_vars, num_patches, d_model)

        return patches, num_patches


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
        Returns:
            x + pe: [seq_len, batch_size, d_model]
        """
        return x + self.pe[:x.size(0), :]


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                   mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: [batch_size, n_heads, seq_len, d_k]
            k: [batch_size, n_heads, seq_len, d_k]
            v: [batch_size, n_heads, seq_len, d_k]
        Returns:
            output: [batch_size, n_heads, seq_len, d_k]
            attention_weights: [batch_size, n_heads, seq_len, seq_len]
        """
        d_k = q.size(-1)

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(d_k)

        # 应用mask（如果有）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 应用注意力权重
        output = torch.matmul(attention_weights, v)

        return output, attention_weights

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            q, k, v: [batch_size, seq_len, d_model]
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = q.shape

        # 线性变换
        Q = self.w_q(q).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 多头注意力
        attention_output, _ = self.scaled_dot_product_attention(Q, K, V, mask)

        # 连接多头
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )

        # 输出投影
        output = self.w_o(attention_output)

        return output


class FeedForward(nn.Module):
    """前馈网络"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = 'gelu'):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        if activation == 'gelu':
            self.activation = F.gelu
        elif activation == 'relu':
            self.activation = F.relu
        else:
            self.activation = F.tanh

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, activation: str = 'gelu'):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        # 自注意力 + 残差连接 + 层归一化
        attn_output = self.attention(x, x, x, mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)

        # 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = x + self.dropout(ff_output)
        x = self.norm2(x)

        return x


class VQPatchEmbedding(nn.Module):
    """VQ增强的Patch嵌入层"""

    def __init__(self, d_model: int, patch_len: int, stride: int,
                 vq_vocab_size: int = 256, vq_embedding_dim: int = None,
                 use_vq: bool = True, commitment_cost: float = 0.25):
        super().__init__()

        self.use_vq = use_vq
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        if vq_embedding_dim is None:
            vq_embedding_dim = d_model

        # Patch投影
        self.patch_projection = nn.Linear(patch_len, d_model)

        # VQ组件
        if use_vq:
            self.vq_embedding_dim = vq_embedding_dim

            # VQ嵌入表
            self.vq_embeddings = nn.Parameter(torch.randn(vq_vocab_size, vq_embedding_dim) * 0.1)
            self.vq_vocab_size = vq_vocab_size
            self.commitment_cost = commitment_cost

            # 如果维度不匹配，添加投影层
            if vq_embedding_dim != d_model:
                self.vq_projection = nn.Linear(d_model, vq_embedding_dim)
                self.vq_back_projection = nn.Linear(vq_embedding_dim, d_model)
            else:
                self.vq_projection = nn.Identity()
                self.vq_back_projection = nn.Identity()

    def vq_quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        VQ量化

        Args:
            z: [batch_size * n_vars * num_patches, embedding_dim]

        Returns:
            vq_loss: VQ损失
            quantized: 量化后的向量
            perplexity: 困惑度
        """
        # 计算距离
        distances = torch.sum(z ** 2, dim=1, keepdim=True) + \
                   torch.sum(self.vq_embeddings ** 2, dim=1) - \
                   2 * torch.matmul(z, self.vq_embeddings.t())

        # 获取最近的编码
        encoding_indices = torch.argmin(distances, dim=1)

        # 创建one-hot编码
        encodings = torch.zeros(encoding_indices.shape[0], self.vq_vocab_size, device=z.device)
        encodings.scatter_(1, encoding_indices.unsqueeze(1), 1)

        # 量化
        quantized = torch.matmul(encodings, self.vq_embeddings)

        # 计算VQ损失
        e_latent_loss = F.mse_loss(quantized.detach(), z)
        q_latent_loss = F.mse_loss(quantized, z.detach())
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # 直通估计器
        quantized = z + (quantized - z).detach()

        # 计算困惑度
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return vq_loss, quantized, perplexity

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            x: [batch_size, n_vars, seq_len]
        Returns:
            patches: [batch_size * n_vars, num_patches, d_model]
            vq_loss: VQ损失
            perplexity: 困惑度
            num_patches: patch数量
        """
        batch_size, n_vars, seq_len = x.shape

        # 提取patches
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # patches: [batch_size, n_vars, num_patches, patch_len]

        num_patches = patches.shape[2]

        # 投影到d_model
        patches = self.patch_projection(patches)
        # patches: [batch_size, n_vars, num_patches, d_model]

        # 重塑
        patches = patches.reshape(batch_size * n_vars, num_patches, self.d_model)

        # VQ量化
        vq_loss = torch.tensor(0.0, device=x.device)
        perplexity = None

        if self.use_vq:
            patches_flat = patches.view(-1, self.d_model)
            patches_flat = self.vq_projection(patches_flat)

            vq_loss, quantized_flat, perplexity = self.vq_quantize(patches_flat)

            quantized_flat = self.vq_back_projection(quantized_flat)
            patches = quantized_flat.view(batch_size * n_vars, num_patches, self.d_model)

        return patches, vq_loss, perplexity, num_patches


class PatchTST_backbone_codebook(nn.Module):
    """支持VQ的PatchTST主干网络"""

    def __init__(self, c_in: int, context_window: int, patch_len: int, stride: int,
                 max_seq_len: int = 1024, n_layers: int = 3, d_model: int = 128,
                 n_heads: int = 8, d_k: Optional[int] = None, d_v: Optional[int] = None,
                 d_ff: int = 256, dropout: float = 0.1, act: str = "gelu",
                 key_padding_mask: str = 'auto', padding_var: Optional[int] = None,
                 attn_mask: Optional[torch.Tensor] = None, res_attention: bool = True,
                 pre_norm: bool = False, store_attn: bool = False,
                 pe: str = 'zeros', learn_pe: bool = True, fc_dropout: float = 0.,
                 head_dropout: float = 0, padding_patch: Optional[int] = None,
                 individual: bool = False, revin: bool = True, affine: bool = True,
                 subtract_last: bool = False, verbose: bool = False,
                 # VQ相关参数
                 use_vq: bool = True, vq_vocab_size: int = 256,
                 vq_embedding_dim: Optional[int] = None,
                 vq_commitment_cost: float = 0.25, **kwargs):

        super().__init__()

        # 基本参数
        self.c_in = c_in
        self.context_window = context_window
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.use_vq = use_vq
        self.revin = revin

        # RevIN
        if self.revin:
            from layers.RevIN import RevIN
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # 计算patch数量
        patch_num = int((context_window - patch_len) / stride + 1)

        # Patch嵌入
        self.patch_embedding = VQPatchEmbedding(
            d_model=d_model,
            patch_len=patch_len,
            stride=stride,
            vq_vocab_size=vq_vocab_size,
            vq_embedding_dim=vq_embedding_dim,
            use_vq=use_vq,
            commitment_cost=vq_commitment_cost
        )

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_seq_len)

        # Transformer编码器
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout, act)
            for _ in range(n_layers)
        ])

        # 层归一化
        self.norm = nn.LayerNorm(d_model)

        if verbose:
            print(f"🔧 PatchTST Backbone with VQ built:")
            print(f"   - Input channels: {c_in}")
            print(f"   - Context window: {context_window}")
            print(f"   - Patch length: {patch_len}")
            print(f"   - Stride: {stride}")
            print(f"   - Number of patches: {patch_num}")
            print(f"   - Model dimension: {d_model}")
            print(f"   - Number of layers: {n_layers}")
            print(f"   - VQ enabled: {use_vq}")
            if use_vq:
                print(f"   - VQ vocab size: {vq_vocab_size}")
                print(f"   - VQ embedding dim: {vq_embedding_dim if vq_embedding_dim else d_model}")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播

        Args:
            x: [batch_size, n_vars, seq_len]

        Returns:
            output: 编码后的特征 [batch_size * n_vars, num_patches, d_model]
            vq_loss: VQ损失
            info: 额外信息字典
        """
        info = {}
        batch_size, n_vars, seq_len = x.shape

        # RevIN归一化
        if self.revin:
            x = x.permute(0, 2, 1)  # [batch_size, seq_len, n_vars]
            x = self.revin_layer(x, 'norm')
            x = x.permute(0, 2, 1)  # [batch_size, n_vars, seq_len]

        # Patch嵌入和VQ量化
        patches, vq_loss, perplexity, num_patches = self.patch_embedding(x)
        # patches: [batch_size * n_vars, num_patches, d_model]

        # 添加位置编码
        patches = patches.transpose(0, 1)  # [num_patches, batch_size * n_vars, d_model]
        patches = self.positional_encoding(patches)
        patches = patches.transpose(0, 1)  # [batch_size * n_vars, num_patches, d_model]

        # Transformer编码
        for transformer_block in self.transformer_blocks:
            patches = transformer_block(patches)

        # 最终归一化
        patches = self.norm(patches)

        # 记录信息
        info['num_patches'] = num_patches
        info['batch_size'] = batch_size
        info['n_vars'] = n_vars
        if perplexity is not None:
            info['perplexity'] = perplexity

        return patches, vq_loss, info


def create_patchtst_backbone(configs):
    """创建PatchTST主干网络的工厂函数"""
    return PatchTST_backbone_codebook(
        c_in=configs.enc_in,
        context_window=configs.seq_len,
        patch_len=configs.patch_len,
        stride=configs.stride,
        n_layers=configs.e_layers,
        d_model=configs.d_model,
        n_heads=configs.n_heads,
        d_ff=configs.d_ff,
        dropout=configs.dropout,
        act=configs.activation,
        use_vq=getattr(configs, 'use_vq', True),
        vq_vocab_size=getattr(configs, 'vq_vocab_size', 256),
        vq_embedding_dim=getattr(configs, 'vq_embedding_dim', None),
        vq_commitment_cost=getattr(configs, 'vq_commitment_cost', 0.25),
        revin=getattr(configs, 'use_rev_in', True)
    )


if __name__ == "__main__":
    # 测试主干网络
    from types import SimpleNamespace

    configs = SimpleNamespace(
        enc_in=7,
        seq_len=336,
        patch_len=16,
        stride=8,
        e_layers=3,
        d_model=128,
        n_heads=8,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        use_vq=True,
        vq_vocab_size=256,
        vq_embedding_dim=64,
        use_rev_in=True
    )

    backbone = create_patchtst_backbone(configs)

    # 测试前向传播
    x = torch.randn(4, 7, 336)
    output, vq_loss, info = backbone(x)

    print(f"✅ Backbone test successful!")
    print(f"   - Input shape: {x.shape}")
    print(f"   - Output shape: {output.shape}")
    print(f"   - VQ loss: {vq_loss.item():.6f}")
    print(f"   - Info: {info}")