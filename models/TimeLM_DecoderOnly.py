"""
TimeLM_DecoderOnly: Decoder-Only Transformer for time-series language modeling.
- Shares the same patch/tokenization strategy as TimeLM;
- Trains by concatenating history and future tokens with a causal mask, but only computes
  loss on the future segment;
- Infers autoregressively on top of history tokens without an encoder.
"""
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
        self.n_tokens = 512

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

        # Load pretrained KMeans codebook
        kmeans_path = '/root/autodl-tmp/intern/Yi/PatchTST/tokenization/kmeans_k512/kmeans_model.pkl'
        with open(kmeans_path, 'rb') as f:
            kmeans = pickle.load(f)
        self.register_buffer('codebook', torch.from_numpy(kmeans.cluster_centers_).float())
        print(f"Loaded KMeans codebook: {self.codebook.shape}")

        # Model components
        self.token_embedding = nn.Embedding(self.n_tokens, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model, self.dropout)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=self.n_layers)
        self.output_head = nn.Linear(self.d_model, self.n_tokens)
        self.bos_token_id = 0

        self._init_weights()

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def patchify(self, x):
        B, nvars, seq_len = x.shape
        n_patches = seq_len // self.patch_size
        return x.reshape(B, nvars, n_patches, self.patch_size)

    def unpatchify(self, patches):
        B, nvars, n_patches, patch_size = patches.shape
        return patches.reshape(B, nvars, n_patches * patch_size)

    def tokenize(self, patches):
        B, nvars, n_patches, patch_size = patches.shape
        patches_flat = patches.reshape(-1, patch_size)
        distances = torch.cdist(patches_flat, self.codebook)
        token_ids = torch.argmin(distances, dim=-1)
        return token_ids.reshape(B, nvars, n_patches).long()

    def detokenize(self, token_ids):
        return self.codebook[token_ids]

    def _generate_causal_mask(self, seq_len, device):
        mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def _run_decoder(self, token_ids):
        embeddings = self.token_embedding(token_ids)
        embeddings = self.pos_encoder(embeddings)
        mask = self._generate_causal_mask(token_ids.size(1), token_ids.device)
        hidden = self.transformer(embeddings, mask=mask)
        return hidden

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x, y=None):
        # x: [B, seq_len, nvars]
        x = x.permute(0, 2, 1)
        B, nvars, _ = x.shape
        device = x.device

        input_patches = self.patchify(x)
        input_token_ids = self.tokenize(input_patches)
        input_token_ids_flat = input_token_ids.reshape(B * nvars, self.n_patches_in)
        bos_tokens = torch.full((B * nvars, 1), self.bos_token_id, dtype=torch.long, device=device)

        if self.training and y is not None:
            y = y[:, -self.pred_len:, :]
            y = y.permute(0, 2, 1)
            target_patches = self.patchify(y)
            target_token_ids = self.tokenize(target_patches)
            target_token_ids_flat = target_token_ids.reshape(B * nvars, self.n_patches_out)

            full_tokens = torch.cat([input_token_ids_flat, target_token_ids_flat], dim=1)
            decoder_inputs = torch.cat([bos_tokens, full_tokens[:, :-1]], dim=1)
            hidden = self._run_decoder(decoder_inputs)
            logits = self.output_head(hidden)
            future_logits = logits[:, self.n_patches_in:, :]
            return future_logits, target_token_ids_flat

        current_sequence = input_token_ids_flat
        generated_tokens = []
        for _ in range(self.n_patches_out):
            decoder_inputs = torch.cat([bos_tokens, current_sequence], dim=1)
            hidden = self._run_decoder(decoder_inputs)
            next_logits = self.output_head(hidden[:, -1:, :]).squeeze(1)
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            generated_tokens.append(next_token)
            current_sequence = torch.cat([current_sequence, next_token], dim=1)

        predicted_token_ids = torch.cat(generated_tokens, dim=1)
        predicted_token_ids = predicted_token_ids.reshape(B, nvars, self.n_patches_out)
        predicted_patches = self.detokenize(predicted_token_ids)
        output = self.unpatchify(predicted_patches)
        return output.permute(0, 2, 1)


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
