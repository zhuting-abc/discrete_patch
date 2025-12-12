"""
TimeLM: Time Series Language Model with Tokenization
使用预训练的 K-Means codebook 进行 tokenization
训练时在 token 空间计算交叉熵损失，推理时 detokenize 回连续值
"""
import torch
import torch.nn as nn
import numpy as np
import pickle
import os

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # Basic configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

        # Patch configs
        self.patch_size = 32
        self.stride = 32

        # Token configs
        self.n_tokens = 512  # KMeans 聚类数

        # Calculate patches
        self.n_patches_in = self.seq_len // self.patch_size
        self.n_patches_out = self.pred_len // self.patch_size

        assert self.seq_len % 32 == 0 and self.pred_len % 32 == 0, \
            f"seq_len ({self.seq_len}) and pred_len ({self.pred_len}) must be divisible by 32"

        # Transformer configs
        self.d_model = getattr(configs, 'd_model', 256)
        self.n_heads = getattr(configs, 'n_heads', 8)
        self.d_ff = getattr(configs, 'd_ff', 1024)
        self.n_layers = getattr(configs, 'e_layers', 3)
        self.dropout = getattr(configs, 'dropout', 0.1)

        # 加载预训练的 KMeans codebook
        kmeans_path = '/root/autodl-tmp/intern/Yi/PatchTST/tokenization/kmeans_k512/kmeans_model.pkl'
        with open(kmeans_path, 'rb') as f:
            kmeans = pickle.load(f)

        # 注册为 buffer（不参与训练，但会随模型保存/加载）
        self.register_buffer('codebook', torch.from_numpy(kmeans.cluster_centers_).float())
        print(f"Loaded KMeans codebook: {self.codebook.shape}")

        # Token embedding (类似词嵌入)
        self.token_embedding = nn.Embedding(self.n_tokens, self.d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(self.d_model, self.dropout)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.n_layers)

        # Output: 预测 token logits (分类头)
        self.output_head = nn.Linear(self.d_model, self.n_tokens)

        # BOS token ID (使用 token 0 作为 BOS)
        self.bos_token_id = 0

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def patchify(self, x):
        """将时间序列切分为 patches"""
        # x: [B, nvars, seq_len]
        B, nvars, seq_len = x.shape
        n_patches = seq_len // self.patch_size
        patches = x.reshape(B, nvars, n_patches, self.patch_size)
        return patches

    def unpatchify(self, patches):
        """将 patches 重组为时间序列"""
        # patches: [B, nvars, n_patches, patch_size]
        B, nvars, n_patches, patch_size = patches.shape
        x = patches.reshape(B, nvars, n_patches * patch_size)
        return x

    def tokenize(self, patches):
        """
        将 patches 转换为 token IDs
        patches: [B, nvars, n_patches, patch_size]
        返回: [B, nvars, n_patches] 的 token IDs
        """
        B, nvars, n_patches, patch_size = patches.shape

        # Flatten: [B*nvars*n_patches, patch_size]
        patches_flat = patches.reshape(-1, patch_size)

        # 计算与所有 codebook 中心的距离
        # patches_flat: [N, 32], codebook: [512, 32]
        # distances: [N, 512]
        distances = torch.cdist(patches_flat, self.codebook)

        # 找到最近的聚类中心
        token_ids = torch.argmin(distances, dim=-1)  # [N]

        # Reshape: [B, nvars, n_patches]
        token_ids = token_ids.reshape(B, nvars, n_patches)

        return token_ids.long()

    def detokenize(self, token_ids):
        """
        将 token IDs 转换回 patches
        token_ids: [B, nvars, n_patches]
        返回: [B, nvars, n_patches, patch_size]
        """
        # Codebook lookup
        patches = self.codebook[token_ids]  # [B, nvars, n_patches, patch_size]
        return patches

    def forward(self, x, y=None):
        """
        x: [B, seq_len, nvars] 输入序列
        y: [B, pred_len, nvars] 目标序列（训练时提供，推理时为 None）

        返回:
        - 训练时: (token_logits, target_token_ids) 用于计算 CrossEntropyLoss
        - 推理时: predicted_patches [B, pred_len, nvars] 用于计算 MSE
        """
        # x: [B, seq_len, nvars] -> [B, nvars, seq_len]
        x = x.permute(0, 2, 1)
        B, nvars, seq_len = x.shape
        device = x.device

        # Patchify
        input_patches = self.patchify(x)  # [B, nvars, n_patches_in, patch_size]

        # Tokenize
        input_token_ids = self.tokenize(input_patches)  # [B, nvars, n_patches_in]

        # Flatten for channel-independent: [B*nvars, n_patches_in]
        input_token_ids_flat = input_token_ids.reshape(B * nvars, self.n_patches_in)

        # Token embedding
        src_embedded = self.token_embedding(input_token_ids_flat)  # [B*nvars, n_patches_in, d_model]
        src_embedded = self.pos_encoder(src_embedded)

        # Encode
        memory = self.encoder(src_embedded)  # [B*nvars, n_patches_in, d_model]

        # Decode
        if self.training and y is not None:
            # ============ 训练模式：Teacher forcing ============
            # y: [B, label_len + pred_len, nvars] -> 只取最后 pred_len
            y = y[:, -self.pred_len:, :]  # [B, pred_len, nvars]
            y = y.permute(0, 2, 1)  # [B, nvars, pred_len]
            target_patches = self.patchify(y)  # [B, nvars, n_patches_out, patch_size]

            # Tokenize target
            target_token_ids = self.tokenize(target_patches)  # [B, nvars, n_patches_out]
            target_token_ids_flat = target_token_ids.reshape(B * nvars, self.n_patches_out)

            # Embed target tokens
            tgt_embedded = self.token_embedding(target_token_ids_flat)  # [B*nvars, n_patches_out, d_model]

            # Shift right with BOS
            bos_tokens = torch.full((B * nvars, 1), self.bos_token_id, dtype=torch.long, device=device)
            bos_embedded = self.token_embedding(bos_tokens)  # [B*nvars, 1, d_model]
            tgt_embedded = torch.cat([bos_embedded, tgt_embedded[:, :-1, :]], dim=1)
            tgt_embedded = self.pos_encoder(tgt_embedded)

            # Causal mask
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(self.n_patches_out).to(device)

            # Decode
            decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)

            # Predict token logits
            token_logits = self.output_head(decoder_out)  # [B*nvars, n_patches_out, n_tokens]

            # 返回 logits 和 target token IDs（用于计算 CrossEntropyLoss）
            return token_logits, target_token_ids_flat

        else:
            # ============ 推理模式：Autoregressive ============
            bos_tokens = torch.full((B * nvars, 1), self.bos_token_id, dtype=torch.long, device=device)
            current_tokens = bos_tokens  # [B*nvars, 1]

            predicted_token_ids = []

            for step in range(self.n_patches_out):
                # Embed current tokens
                tgt_embedded = self.token_embedding(current_tokens)  # [B*nvars, step+1, d_model]
                tgt_embedded = self.pos_encoder(tgt_embedded)

                # Causal mask
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(step + 1).to(device)

                # Decode
                decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)

                # Predict next token
                next_logits = self.output_head(decoder_out[:, -1:, :])  # [B*nvars, 1, n_tokens]
                next_token_id = torch.argmax(next_logits, dim=-1)  # [B*nvars, 1]

                predicted_token_ids.append(next_token_id)

                # Append to sequence
                current_tokens = torch.cat([current_tokens, next_token_id], dim=1)

            # Concatenate: [B*nvars, n_patches_out]
            predicted_token_ids = torch.cat(predicted_token_ids, dim=1)

            # Reshape: [B, nvars, n_patches_out]
            predicted_token_ids = predicted_token_ids.reshape(B, nvars, self.n_patches_out)

            # Detokenize
            predicted_patches = self.detokenize(predicted_token_ids)  # [B, nvars, n_patches_out, patch_size]

            # Unpatchify
            output = self.unpatchify(predicted_patches)  # [B, nvars, pred_len]
            output = output.permute(0, 2, 1)  # [B, pred_len, nvars]

            return output


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
