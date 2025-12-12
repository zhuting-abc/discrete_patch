#!/usr/bin/env python3
"""
VQ-PatchTST分类任务模型
基于预训练codebook的时间序列分类预测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from typing import Optional, Tuple, Dict

from layers.PatchTST_backbone_codebook import PatchTST_backbone_codebook
from layers.RevIN import RevIN


class VQCodebook(nn.Module):
    """预训练VQ Codebook加载器"""

    def __init__(self, codebook_path: str, dataset_name: str, pretrained_vq_path: Optional[str] = None):
        super().__init__()

        self.codebook_path = codebook_path
        self.dataset_name = dataset_name.lower()
        self.pretrained_vq_path = pretrained_vq_path

        # 加载预训练的codebook
        self.load_pretrained_codebook()

    def load_pretrained_codebook(self):
        """加载预训练的VQ codebook"""

        # 优先使用指定的预训练VQ路径
        if self.pretrained_vq_path and os.path.exists(self.pretrained_vq_path):
            print(f"[LOADING] Loading specified pre-trained VQ from {self.pretrained_vq_path}")
            codebook_file = self.pretrained_vq_path
        else:
            # 使用原有的逻辑
            codebook_file = os.path.join(self.codebook_path, f'{self.dataset_name}_codebook.pt')

        if os.path.exists(codebook_file):
            print(f"[LOADING] Loading pre-trained codebook for {self.dataset_name}")
            try:
                # 首先尝试安全加载
                codebook_data = torch.load(codebook_file, map_location='cpu', weights_only=True)
            except Exception as e:
                print(f"[WARNING] Safe load failed, trying unsafe load: {e}")
                try:
                    # 回退到不安全加载
                    codebook_data = torch.load(codebook_file, map_location='cpu', weights_only=False)
                except Exception as e2:
                    print(f"[ERROR] Both safe and unsafe loads failed: {e2}")
                    # 使用通用codebook作为回退
                    return self._load_generic_codebook()

            if isinstance(codebook_data, dict) and 'embeddings' in codebook_data:
                self.embeddings = nn.Parameter(codebook_data['embeddings'])
                self.vocab_size = codebook_data.get('vocab_size', self.embeddings.size(0))
                self.embedding_dim = codebook_data.get('embedding_dim', self.embeddings.size(1))
            else:
                # 兼容不同的保存格式
                if isinstance(codebook_data, dict):
                    # 处理完整VQVAE模型格式
                    if "model" in codebook_data and "quantizer.embedding" in codebook_data["model"]:
                        # 从完整模型中提取quantizer embedding
                        self.embeddings = nn.Parameter(codebook_data["model"]["quantizer.embedding"])
                        self.vocab_size = self.embeddings.size(0)
                        self.embedding_dim = self.embeddings.size(1)
                    elif "embeddings" in codebook_data:
                        # 标准embeddings格式
                        self.embeddings = nn.Parameter(codebook_data["embeddings"])
                        self.vocab_size = codebook_data.get("vocab_size", self.embeddings.size(0))
                        self.embedding_dim = codebook_data.get("embedding_dim", self.embeddings.size(1))
                    else:
                        # 寻找第一个形状合适的张量
                        for key, value in codebook_data.items():
                            if hasattr(value, "shape") and len(value.shape) == 2:
                                self.embeddings = nn.Parameter(value)
                                self.vocab_size = self.embeddings.size(0)
                                self.embedding_dim = self.embeddings.size(1)
                                break
                        else:
                            raise Exception("No suitable embedding tensor found in VQVAE model")
                else:
                    # 直接是张量格式
                    self.embeddings = nn.Parameter(codebook_data)
                self.vocab_size = self.embeddings.size(0)
                self.embedding_dim = self.embeddings.size(1)

            print(f"   - Vocab size: {self.vocab_size}")
            print(f"   - Embedding dim: {self.embedding_dim}")
        else:
            # 使用通用codebook作为回退
            return self._load_generic_codebook()

    def _load_generic_codebook(self):
        """加载通用codebook作为回退选项"""
        print(f"Warning: Using generic codebook as fallback")

        # 优先尝试使用干净的codebook文件
        generic_codebook = os.path.join(self.codebook_path, 'quantizer_embedding_clean.pt')

        if os.path.exists(generic_codebook):
            try:
                # 直接加载干净的embedding tensor
                embedding = torch.load(generic_codebook, map_location="cpu", weights_only=True)

                if isinstance(embedding, torch.Tensor):
                    print(f"[SUCCESS] Loaded clean VQ embedding from {generic_codebook}")
                    self.embeddings = nn.Parameter(embedding)
                    self.vocab_size = self.embeddings.size(0)
                    self.embedding_dim = self.embeddings.size(1)
                    print(f"   - Vocab size: {self.vocab_size}")
                    print(f"   - Embedding dim: {self.embedding_dim}")
                elif isinstance(embedding, dict):
                    # 如果是字典格式，提取embedding
                    if 'embeddings' in embedding:
                        self.embeddings = nn.Parameter(embedding['embeddings'])
                        self.vocab_size = embedding.get('vocab_size', self.embeddings.size(0))
                        self.embedding_dim = embedding.get('embedding_dim', self.embeddings.size(1))
                        print(f"[SUCCESS] Loaded VQ embedding from dict")
                        print(f"   - Vocab size: {self.vocab_size}")
                        print(f"   - Embedding dim: {self.embedding_dim}")
                    else:
                        raise Exception("No embeddings key found in dict")
                else:
                    raise Exception("Unexpected embedding format")

            except Exception as e:
                print(f"Warning: Failed to load clean codebook: {e}")
                print("Initializing randomly instead")
                self.vocab_size = 256
                self.embedding_dim = 64
                self.embeddings = nn.Parameter(torch.randn(self.vocab_size, self.embedding_dim) * 0.1)
        else:
            # 如果都没有找到，随机初始化
            print(f"Warning: No pre-trained codebook found, initializing randomly")
            self.vocab_size = 256
            self.embedding_dim = 64
            self.embeddings = nn.Parameter(torch.randn(self.vocab_size, self.embedding_dim) * 0.1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        VQ量化前向传播

        Args:
            z: [batch_size, seq_len, embedding_dim]

        Returns:
            vq_loss: VQ损失
            quantized: 量化后的向量
            perplexity: 困惑度
            encodings: 编码矩阵
        """
        # 重塑为2D
        z_shape = z.shape
        z_flat = z.reshape(-1, self.embedding_dim)

        # 计算距离
        distances = torch.sum(z_flat ** 2, dim=1, keepdim=True) + \
                   torch.sum(self.embeddings ** 2, dim=1) - \
                   2 * torch.matmul(z_flat, self.embeddings.t())

        # 获取最近的编码
        encoding_indices = torch.argmin(distances, dim=1)

        # 创建one-hot编码
        encodings = torch.zeros(encoding_indices.shape[0], self.vocab_size, device=z.device)
        encodings.scatter_(1, encoding_indices.unsqueeze(1), 1)

        # 量化
        quantized = torch.matmul(encodings, self.embeddings)
        quantized = quantized.view(z_shape)

        # 计算VQ损失
        e_latent_loss = F.mse_loss(quantized.detach(), z)
        q_latent_loss = F.mse_loss(quantized, z.detach())
        vq_loss = q_latent_loss + 0.25 * e_latent_loss

        # 直通估计器
        quantized = z + (quantized - z).detach()

        # 计算困惑度
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return vq_loss, quantized, perplexity, encodings


class PatchTSTClassifier(nn.Module):
    """VQ-PatchTST时间序列分类模型"""

    def __init__(self, configs):
        super().__init__()

        # 基本参数
        self.c_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.n_classes = getattr(configs, 'n_classes', 10)  # 分类数量

        # 模型参数
        self.d_model = configs.d_model
        self.n_heads = configs.n_heads
        self.e_layers = configs.e_layers
        self.d_ff = configs.d_ff
        self.dropout = configs.dropout
        self.activation = configs.activation

        # VQ参数
        self.use_vq = getattr(configs, 'use_vq', True)
        self.codebook_path = getattr(configs, 'codebook_path', './codebook')
        self.dataset_name = getattr(configs, 'dataset_name', 'generic')
        self.pretrained_vq_path = getattr(configs, 'pretrained_vq_path', None)

        # RevIN参数
        self.use_rev_in = getattr(configs, 'use_rev_in', True)

        # 构建模型组件
        self._build_model()

    def _build_model(self):
        """构建模型组件"""

        # RevIN归一化层
        if self.use_rev_in:
            self.rev_in = RevIN(self.c_in, affine=True, subtract_last=True)

        # 不使用Unfold，而是手动实现时间序列patch提取

        # 计算patch数量
        self.num_patches = (self.seq_len - self.patch_len) // self.stride + 1

        # Patch投影层
        self.patch_projection = nn.Linear(self.c_in, self.d_model)

        # VQ Codebook
        if self.use_vq:
            self.vq_codebook = VQCodebook(self.codebook_path, self.dataset_name, self.pretrained_vq_path)
            # 如果codebook维度不匹配，添加投影层
            if hasattr(self.vq_codebook, 'embedding_dim'):
                if self.vq_codebook.embedding_dim != self.d_model:
                    self.vq_projection = nn.Linear(self.d_model, self.vq_codebook.embedding_dim)
                    self.vq_back_projection = nn.Linear(self.vq_codebook.embedding_dim, self.d_model)
                else:
                    self.vq_projection = nn.Identity()
                    self.vq_back_projection = nn.Identity()
            else:
                self.vq_projection = nn.Identity()
                self.vq_back_projection = nn.Identity()

        # 位置编码
        self.pos_encoding = nn.Parameter(torch.randn(1, self.num_patches, self.d_model))

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, self.e_layers)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.d_model * self.num_patches, self.d_model),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.n_classes)
        )

        print(f"PatchTST Classifier built:")
        print(f"   - Input channels: {self.c_in}")
        print(f"   - Sequence length: {self.seq_len}")
        print(f"   - Patch length: {self.patch_len}")
        print(f"   - Number of patches: {self.num_patches}")
        print(f"   - Model dimension: {self.d_model}")
        print(f"   - Number of classes: {self.n_classes}")
        print(f"   - VQ enabled: {self.use_vq}")

    def extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取时间序列patches

        Args:
            x: [batch_size, seq_len, c_in]

        Returns:
            patches: [batch_size, num_patches, patch_len, c_in]
        """
        batch_size, seq_len, c_in = x.shape

        # 创建patches
        patches = []
        for i in range(0, seq_len - self.patch_len + 1, self.stride):
            patch = x[:, i:i + self.patch_len, :]  # [batch_size, patch_len, c_in]
            patches.append(patch)

        # 堆叠patches: [num_patches, batch_size, patch_len, c_in]
        patches = torch.stack(patches, dim=0)

        # 调整维度: [batch_size, num_patches, patch_len, c_in]
        patches = patches.permute(1, 0, 2, 3)

        return patches

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播

        Args:
            x: [batch_size, seq_len, c_in]

        Returns:
            classification_logits: [batch_size, n_classes]
            vq_loss: VQ量化损失
            info: 额外信息字典
        """
        batch_size = x.shape[0]
        info = {}

        # RevIN归一化
        if self.use_rev_in:
            x = self.rev_in(x, mode='norm')

        # 提取patches
        patches = self.extract_patches(x)
        # patches: [batch_size, num_patches, patch_len, c_in]

        # Patch平均池化到1D特征
        patches_features = torch.mean(patches, dim=2)
        # patches_features: [batch_size, num_patches, c_in]

        # 投影到模型维度
        patches_features = self.patch_projection(patches_features)
        # patches_features: [batch_size, num_patches, d_model]

        # 添加位置编码
        patches_features = patches_features + self.pos_encoding

        # VQ量化
        vq_loss = torch.tensor(0.0, device=x.device)
        if self.use_vq:
            patches_features = patches_features.view(batch_size * self.num_patches, self.d_model)
            patches_features = self.vq_projection(patches_features)

            vq_loss, quantized, perplexity, encodings = self.vq_codebook(patches_features)

            quantized = self.vq_back_projection(quantized)
            patches_features = quantized.view(batch_size, self.num_patches, self.d_model)

            info['perplexity'] = perplexity
            info['vq_usage'] = torch.mean(encodings.float())

        # Transformer编码
        encoded = self.transformer_encoder(patches_features)
        # encoded: [batch_size, num_patches, d_model]

        # 全局平均池化
        pooled = torch.mean(encoded, dim=1)
        # pooled: [batch_size, d_model]

        # 或者使用展平
        flattened = encoded.view(batch_size, -1)
        # flattened: [batch_size, num_patches * d_model]

        # 分类
        classification_logits = self.classifier(flattened)
        # classification_logits: [batch_size, n_classes]

        return classification_logits, vq_loss, info

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测类别

        Args:
            x: [batch_size, seq_len, c_in]

        Returns:
            predicted_classes: [batch_size]
        """
        self.eval()
        with torch.no_grad():
            logits, _, _ = self.forward(x)
            predicted_classes = torch.argmax(logits, dim=-1)

        return predicted_classes


def create_classification_model(configs):
    """创建分类模型的工厂函数"""
    return PatchTSTClassifier(configs)


if __name__ == "__main__":
    # 测试模型
    from types import SimpleNamespace

    # 模拟配置
    configs = SimpleNamespace(
        enc_in=7,
        seq_len=336,
        pred_len=96,
        patch_len=16,
        stride=8,
        n_classes=10,
        d_model=128,
        n_heads=8,
        e_layers=3,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        use_vq=True,
        codebook_path='./codebook',
        dataset_name='etth1',
        use_rev_in=True
    )

    # 创建模型
    model = create_classification_model(configs)

    # 测试前向传播
    x = torch.randn(4, 336, 7)
    logits, vq_loss, info = model(x)

    print(f"OK: Model test successful!")
    print(f"   - Input shape: {x.shape}")
    print(f"   - Output logits shape: {logits.shape}")
    print(f"   - VQ loss: {vq_loss.item():.6f}")
    print(f"   - Perplexity: {info.get('perplexity', 'N/A')}")

    # 测试预测
    predicted_classes = model.predict(x)
    print(f"   - Predicted classes: {predicted_classes.shape}")