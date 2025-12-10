import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.PatchTST_backbone import TSTiEncoder
from layers.RevIN import RevIN


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual
        return self.act(x)


class SimpleRevIN1D(nn.Module):
    def __init__(self, patch_len: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, patch_len))
        self.beta = nn.Parameter(torch.zeros(1, patch_len))
        self.eps = eps
        self._cached_mean = None
        self._cached_std = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        if mode == "norm":
            self._cached_mean = x.mean(dim=-1, keepdim=True)
            self._cached_std = torch.sqrt(
                x.var(dim=-1, keepdim=True, unbiased=False) + self.eps
            )
            x = (x - self._cached_mean) / self._cached_std
            x = x * self.gamma.unsqueeze(1) + self.beta.unsqueeze(1)
            return x
        if mode == "denorm":
            if self._cached_mean is None or self._cached_std is None:
                return x
            x = (x - self.beta.unsqueeze(1)) / (self.gamma.unsqueeze(1) + self.eps)
            x = x * self._cached_std + self._cached_mean
            return x
        raise ValueError(f"Unsupported mode {mode}")


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", torch.zeros(num_embeddings, embedding_dim))
        self.register_buffer("usage_window", torch.zeros(num_embeddings))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # z: [B, D]
        z_flat = z.view(-1, self.embedding_dim)
        dist = (
            z_flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * z_flat @ self.embedding.t()
            + self.embedding.pow(2).sum(dim=1)
        )
        codes = dist.argmin(dim=1)
        quantized = F.embedding(codes, self.embedding)
        quantized = quantized.view_as(z)
        codes = codes.view(z.shape[:-1])
        return quantized, codes


class VQVAEEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.ModuleList(
            [
                nn.Conv1d(1, hidden, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                ResidualBlock1D(hidden),
                ResidualBlock1D(hidden),
                nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            x = layer(x)
        x = x.mean(dim=-1)
        return x


class VQVAEDecoder(nn.Module):
    def __init__(self, embedding_dim: int, hidden: int, patch_len: int):
        super().__init__()
        self.hidden = hidden
        self.patch_len = patch_len
        self.fc = nn.Linear(embedding_dim, hidden * 4)
        self.net = nn.ModuleList(
            [
                nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                ResidualBlock1D(hidden),
                nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                nn.Conv1d(hidden, 1, kernel_size=3, padding=1),
            ]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(-1, self.hidden, 4)
        for layer in self.net:
            x = layer(x)
        return x


class FrozenVQVAE(nn.Module):
    def __init__(
        self,
        patch_len: int,
        embedding_dim: int,
        num_embeddings: int,
        hidden: int,
        ckpt_path: str,
        use_revin: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.patch_len = patch_len
        self.use_revin = use_revin
        self.revin = SimpleRevIN1D(patch_len) if use_revin else None
        self.encoder = VQVAEEncoder(hidden)
        self.quantizer = VectorQuantizerEMA(num_embeddings, embedding_dim)
        self.decoder = VQVAEDecoder(embedding_dim, hidden, patch_len)

        state = torch.load(ckpt_path, map_location=device)
        state_dict = state["model"] if isinstance(state, dict) else state
        self.load_state_dict(state_dict, strict=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def encode_indices(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, patch_len]
        if self.use_revin:
            x = self.revin(x, mode="norm")
        z = self.encoder(x)
        _, codes = self.quantizer(z)
        return codes

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [K, embedding_dim]
        x = self.decoder(codes)
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.padding_patch = configs.padding_patch
        self.num_clusters = getattr(configs, "num_clusters", 512)
        self.lambda_offset = getattr(configs, "lambda_offset", 1.0)

        c_in = configs.enc_in
        context_window = configs.seq_len
        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        attn_dropout = 0.0
        act = configs.activation if hasattr(configs, "activation") else "gelu"
        head_dropout = configs.head_dropout
        fc_dropout = configs.fc_dropout
        self.revin_flag = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        self.input_patch_num = int((context_window - self.patch_len) / self.stride + 1)
        if self.padding_patch == "end":
            self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
            self.input_patch_num += 1
        else:
            self.padding_patch_layer = None

        self.pred_patch_num = int(
            math.floor((self.pred_len - self.patch_len) / self.stride) + 1
        )

        self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        self.encoder = TSTiEncoder(
            c_in,
            patch_num=self.input_patch_num,
            patch_len=self.patch_len,
            max_seq_len=configs.seq_len,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_k=None,
            d_v=None,
            d_ff=d_ff,
            norm="BatchNorm",
            attn_dropout=attn_dropout,
            dropout=dropout,
            act=act,
            store_attn=False,
            key_padding_mask="auto",
            padding_var=None,
            attn_mask=None,
            res_attention=True,
            pre_norm=False,
            pe="zeros",
            learn_pe=True,
            verbose=False,
        )

        backbone_dim = d_model * self.input_patch_num
        self.proj_dropout = nn.Dropout(fc_dropout)
        self.cls_head = nn.Linear(backbone_dim, self.pred_patch_num * self.num_clusters)
        self.reg_head = nn.Linear(backbone_dim, self.pred_patch_num * self.patch_len)

        vq_emb_dim = getattr(configs, "vqvae_embedding_dim", 128)
        vq_hidden = getattr(configs, "vqvae_hidden", 128)
        vq_ckpt = getattr(configs, "vqvae_ckpt", "./vqvae_ckpts/vqvae_best.pt")
        self.vq_vae = FrozenVQVAE(
            patch_len=self.patch_len,
            embedding_dim=vq_emb_dim,
            num_embeddings=self.num_clusters,
            hidden=vq_hidden,
            ckpt_path=vq_ckpt,
            use_revin=True,
            device="cpu",
        )
        self._precompute_centroids()

        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def _precompute_centroids(self):
        with torch.no_grad():
            codes = self.vq_vae.quantizer.embedding.detach()
            decoded = self.vq_vae.decode_codes(codes).squeeze(1)
            self.register_buffer("cached_centroids", decoded)

    def _patchify_input(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = x.permute(0, 2, 1)  # [B, C, L]
        if self.revin_flag:
            x = self.revin_layer(x, "norm")
        if self.padding_patch_layer is not None:
            x = self.padding_patch_layer(x)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches.permute(0, 1, 3, 2)  # [B, C, patch_len, patch_num]
        return patches

    def _encode_backbone(self, patches: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(patches)  # [B, C, d_model, patch_num]
        feats = feats.permute(0, 1, 3, 2)  # [B, C, patch_num, d_model]
        b, c, n, d = feats.shape
        feats = feats.reshape(b * c, n * d)
        feats = self.proj_dropout(feats)
        return feats

    def _predict_patches(self, feats_flat: torch.Tensor, batch: int, channels: int):
        logits = self.cls_head(feats_flat)
        logits = logits.view(batch, channels, self.pred_patch_num, self.num_clusters)
        offsets = self.reg_head(feats_flat)
        offsets = offsets.view(batch, channels, self.pred_patch_num, self.patch_len)
        return logits, offsets

    def _depatchify(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: [B, C, N, patch_len]
        b, c, n, l = patches.shape
        total_len = self.patch_len + self.stride * (n - 1)
        seq = patches.new_zeros(b, c, total_len)
        counts = patches.new_zeros(b, c, total_len)
        for i in range(n):
            start = i * self.stride
            end = start + self.patch_len
            seq[:, :, start:end] += patches[:, :, i, :]
            counts[:, :, start:end] += 1
        seq = seq / counts.clamp(min=1.0)
        if total_len > self.pred_len:
            seq = seq[:, :, : self.pred_len]
        elif total_len < self.pred_len:
            pad = self.pred_len - total_len
            seq = F.pad(seq, (0, pad))
        seq = seq.permute(0, 2, 1)  # [B, pred_len, C]
        return seq

    def _patchify_targets(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B, L_out, C]
        y = y.permute(0, 2, 1)  # [B, C, L]
        patches = y.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches[..., : self.pred_patch_num, :]
        patches = patches.permute(0, 1, 3, 2)  # [B, C, patch_len, N]
        patches = patches.permute(0, 1, 3, 2)  # [B, C, N, patch_len]
        return patches

    def forward(self, x: torch.Tensor, return_all: bool = False):
        b, _, c = x.shape
        patches = self._patchify_input(x)
        feats_flat = self._encode_backbone(patches)
        logits, offsets = self._predict_patches(feats_flat, b, c)

        pred_ids = logits.argmax(dim=-1)
        centroids = self.cached_centroids[pred_ids]
        pred_patches = centroids + offsets
        seq = self._depatchify(pred_patches)
        if return_all:
            return seq, logits, offsets
        return seq

    def compute_dual_loss(
        self, batch_y: torch.Tensor, logits: torch.Tensor, offsets: torch.Tensor
    ):
        # batch_y: [B, L_out, C]
        patches = self._patchify_targets(batch_y)
        b, c, n, l = patches.shape
        patches_flat = patches.reshape(b * c * n, l)

        with torch.no_grad():
            vq_inp = patches_flat.unsqueeze(1)
            gt_ids = self.vq_vae.encode_indices(vq_inp)
            gt_centroids = self.cached_centroids[gt_ids]

        target_offsets = patches_flat - gt_centroids

        loss_cls = self.ce_loss(
            logits.reshape(-1, self.num_clusters), gt_ids.view(-1)
        )
        loss_reg = self.mse_loss(
            offsets.reshape(-1, self.patch_len), target_offsets
        )
        loss = loss_cls + self.lambda_offset * loss_reg
        return loss, loss_cls, loss_reg
