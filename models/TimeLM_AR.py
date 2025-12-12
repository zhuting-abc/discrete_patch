"""
TimeLM_AR: Time Series Language Model with scheduled sampling + stochastic decoding
仅使用改进方向三（缓解曝光偏差）：
1. 训练阶段加入 scheduled sampling，自回归混合预测 token 与真值 token；
2. 推理阶段提供温度 / Top-K 采样，减少贪心策略造成的误差累积。
"""
import math
import pickle

import numpy as np
import torch
import torch.nn as nn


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

        assert self.seq_len % 32 == 0 and self.pred_len % 32 == 0, (
            f"seq_len ({self.seq_len}) and pred_len ({self.pred_len}) must be divisible by 32"
        )

        # Transformer configs
        self.d_model = getattr(configs, 'd_model', 256)
        self.n_heads = getattr(configs, 'n_heads', 8)
        self.d_ff = getattr(configs, 'd_ff', 1024)
        self.n_layers = getattr(configs, 'e_layers', 3)
        self.dropout = getattr(configs, 'dropout', 0.1)

        # Scheduled sampling configs
        self.ss_start_prob = getattr(configs, 'ss_start_prob', 0.0)
        self.ss_end_prob = getattr(configs, 'ss_end_prob', 0.4)
        self.ss_schedule = getattr(configs, 'ss_schedule', 'linear')  # linear | cosine
        self.ss_warmup = getattr(configs, 'ss_warmup', 0.0)  # 0~1 之间的训练进度
        self.current_ss_prob = self.ss_start_prob

        # Decoding configs (temperature / Top-K sampling)
        self.decode_strategy = getattr(configs, 'decode_strategy', 'topk')  # greedy | topk | sampling
        self.decode_topk = max(1, getattr(configs, 'decode_topk', 5))
        self.decode_temperature = max(getattr(configs, 'decode_temperature', 1.0), 1e-4)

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
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.n_layers)

        # Output: 预测 token logits (分类头)
        self.output_head = nn.Linear(self.d_model, self.n_tokens)

        # BOS token ID (使用 token 0 作为 BOS)
        self.bos_token_id = 0

        self._init_weights()

    # ------------------------------------------------------------------
    # 基础工具函数
    # ------------------------------------------------------------------
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def patchify(self, x):
        # x: [B, nvars, seq_len]
        B, nvars, seq_len = x.shape
        n_patches = seq_len // self.patch_size
        patches = x.reshape(B, nvars, n_patches, self.patch_size)
        return patches

    def unpatchify(self, patches):
        B, nvars, n_patches, patch_size = patches.shape
        x = patches.reshape(B, nvars, n_patches * patch_size)
        return x

    def tokenize(self, patches):
        B, nvars, n_patches, patch_size = patches.shape
        patches_flat = patches.reshape(-1, patch_size)
        distances = torch.cdist(patches_flat, self.codebook)
        token_ids = torch.argmin(distances, dim=-1)
        token_ids = token_ids.reshape(B, nvars, n_patches)
        return token_ids.long()

    def detokenize(self, token_ids):
        patches = self.codebook[token_ids]
        return patches

    # ------------------------------------------------------------------
    # 前向逻辑：scheduled sampling + 自回归推理
    # ------------------------------------------------------------------
    def forward(self, x, y=None):
        # x: [B, seq_len, nvars] -> [B, nvars, seq_len]
        x = x.permute(0, 2, 1)
        B, nvars, _ = x.shape
        device = x.device

        # Patchify + tokenize encoder输入
        input_patches = self.patchify(x)
        input_token_ids = self.tokenize(input_patches)
        input_token_ids_flat = input_token_ids.reshape(B * nvars, self.n_patches_in)

        # Encode
        src_embedded = self.token_embedding(input_token_ids_flat)
        src_embedded = self.pos_encoder(src_embedded)
        memory = self.encoder(src_embedded)

        if self.training and y is not None:
            # Teacher forcing + scheduled sampling
            y = y[:, -self.pred_len:, :]
            y = y.permute(0, 2, 1)
            target_patches = self.patchify(y)
            target_token_ids = self.tokenize(target_patches)
            target_token_ids_flat = target_token_ids.reshape(B * nvars, self.n_patches_out)

            if self._use_scheduled_sampling():
                token_logits = self._scheduled_sampling_decode(memory, target_token_ids_flat)
            else:
                token_logits = self._teacher_forcing_decode(memory, target_token_ids_flat, device)

            return token_logits, target_token_ids_flat

        # 推理：Autoregressive + 采样策略
        bos_tokens = torch.full((B * nvars, 1), self.bos_token_id, dtype=torch.long, device=device)
        current_tokens = bos_tokens
        predicted_token_ids = []

        for _ in range(self.n_patches_out):
            tgt_embedded = self.token_embedding(current_tokens)
            tgt_embedded = self.pos_encoder(tgt_embedded)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(current_tokens.size(1)).to(device)
            decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)
            next_logits = self.output_head(decoder_out[:, -1:, :])
            next_token_id = self._sample_next_token(next_logits)
            predicted_token_ids.append(next_token_id)
            current_tokens = torch.cat([current_tokens, next_token_id], dim=1)

        predicted_token_ids = torch.cat(predicted_token_ids, dim=1)
        predicted_token_ids = predicted_token_ids.reshape(B, nvars, self.n_patches_out)
        predicted_patches = self.detokenize(predicted_token_ids)
        output = self.unpatchify(predicted_patches)
        output = output.permute(0, 2, 1)
        return output

    # ------------------------------------------------------------------
    # 改进方向三：scheduled sampling / 采样推理辅助函数
    # ------------------------------------------------------------------
    def update_sampling_probability(self, progress: float):
        """由训练脚本传入训练进度 (0-1)，用于动态调整 scheduled sampling 概率"""
        progress = float(max(0.0, min(1.0, progress)))
        if progress < self.ss_warmup:
            effective = 0.0
        else:
            denom = max(1e-6, 1.0 - self.ss_warmup)
            effective = (progress - self.ss_warmup) / denom
        if self.ss_schedule == 'cosine':
            weight = 0.5 - 0.5 * math.cos(math.pi * effective)
        else:  # default linear
            weight = effective
        self.current_ss_prob = self.ss_start_prob + (self.ss_end_prob - self.ss_start_prob) * weight

    def _use_scheduled_sampling(self) -> bool:
        return self.current_ss_prob > 0

    def _teacher_forcing_decode(self, memory, target_token_ids_flat, device):
        tgt_embedded = self.token_embedding(target_token_ids_flat)
        bos_tokens = torch.full((target_token_ids_flat.size(0), 1), self.bos_token_id,
                                dtype=torch.long, device=device)
        bos_embedded = self.token_embedding(bos_tokens)
        tgt_embedded = torch.cat([bos_embedded, tgt_embedded[:, :-1, :]], dim=1)
        tgt_embedded = self.pos_encoder(tgt_embedded)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(self.n_patches_out).to(device)
        decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)
        return self.output_head(decoder_out)

    def _scheduled_sampling_decode(self, memory, target_token_ids_flat):
        device = target_token_ids_flat.device
        Bn = target_token_ids_flat.size(0)
        seq_len = target_token_ids_flat.size(1)
        current_tokens = torch.full((Bn, 1), self.bos_token_id, dtype=torch.long, device=device)
        logits_collector = []

        for step in range(seq_len):
            tgt_embedded = self.token_embedding(current_tokens)
            tgt_embedded = self.pos_encoder(tgt_embedded)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(current_tokens.size(1)).to(device)
            decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)
            step_logits = self.output_head(decoder_out[:, -1:, :])
            logits_collector.append(step_logits)

            next_token_gt = target_token_ids_flat[:, step:step + 1]
            if self.current_ss_prob > 0:
                with torch.no_grad():
                    pred_token = torch.argmax(step_logits, dim=-1)
                bernoulli = torch.rand(Bn, 1, device=device)
                use_pred = (bernoulli < self.current_ss_prob)
                next_token = torch.where(use_pred, pred_token, next_token_gt)
            else:
                next_token = next_token_gt
            current_tokens = torch.cat([current_tokens, next_token], dim=1)

        return torch.cat(logits_collector, dim=1)

    def _sample_next_token(self, logits):
        logits = logits.squeeze(1)
        if self.decode_strategy == 'greedy':
            return torch.argmax(logits, dim=-1, keepdim=True)

        adjusted = logits / self.decode_temperature
        if self.decode_strategy == 'topk':
            k = min(self.decode_topk, adjusted.size(-1))
            topk_vals, topk_idx = torch.topk(adjusted, k, dim=-1)
            probs = torch.softmax(topk_vals, dim=-1)
            sampled = torch.multinomial(probs, 1)
            next_token = topk_idx.gather(-1, sampled)
        else:  # full sampling
            probs = torch.softmax(adjusted, dim=-1)
            sampled = torch.multinomial(probs, 1)
            next_token = sampled
        return next_token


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
