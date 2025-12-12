"""
PatchTST_AR: Autoregressive PatchTST with Encoder-Decoder
Combines PatchTST efficiency with Transformer Decoder generation
Predicts continuous patch values (not discrete tokens) autoregressively
"""
import torch
import torch.nn as nn
import numpy as np
from layers.RevIN import RevIN


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # Basic configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

        # Patch configs
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)

        # Calculate number of patches
        self.n_patches_in = int((self.seq_len - self.patch_len) / self.stride + 1)
        self.n_patches_out = int((self.pred_len - self.patch_len) / self.stride + 1)

        # Padding to ensure coverage
        self.padding_patch = getattr(configs, 'padding_patch', 'end')
        if self.padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
            self.n_patches_in += 1
            self.n_patches_out += 1

        # Transformer configs
        self.d_model = getattr(configs, 'd_model', 128)
        self.n_heads = getattr(configs, 'n_heads', 8)
        self.d_ff = getattr(configs, 'd_ff', 512)
        self.e_layers = getattr(configs, 'e_layers', 3)
        self.d_layers = getattr(configs, 'd_layers', 2)
        self.dropout = getattr(configs, 'dropout', 0.1)
        self.activation = getattr(configs, 'activation', 'gelu')

        # RevIN
        self.revin = getattr(configs, 'revin', 1)
        self.affine = getattr(configs, 'affine', 0)
        self.subtract_last = getattr(configs, 'subtract_last', 0)
        if self.revin:
            self.revin_layer = RevIN(self.enc_in, affine=self.affine, subtract_last=self.subtract_last)

        # Channel independent
        self.individual = getattr(configs, 'individual', 0)

        # Patch embedding: map patch (patch_len dim) to d_model dim
        self.patch_embedding = nn.Linear(self.patch_len, self.d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(self.d_model, self.dropout)
        self.pos_decoder = PositionalEncoding(self.d_model, self.dropout)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.e_layers)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.d_layers)

        # Output head: predict continuous patch values
        if self.individual:
            self.output_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.d_model, self.d_ff),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.d_ff, self.patch_len)
                ) for _ in range(self.enc_in)
            ])
        else:
            self.output_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_ff),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.d_ff, self.patch_len)
            )

        # Start-of-sequence (BOS) patch embedding
        self.bos_embedding = nn.Parameter(torch.randn(1, 1, self.d_model))

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def patchify(self, x, n_patches):
        """
        x: [B, nvars, seq_len]
        returns: [B, nvars, n_patches, patch_len]
        """
        # Padding
        if self.padding_patch == 'end':
            x = self.padding_patch_layer(x)

        # Unfold: sliding window
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        return x

    def unpatchify(self, patches):
        """
        patches: [B, nvars, n_patches, patch_len]
        returns: [B, nvars, seq_len]
        Uses overlapping weighted average
        """
        B, nvars, n_patches, patch_len = patches.shape

        # Calculate output length
        if self.padding_patch == 'end':
            output_len = (n_patches - 1) * self.stride + patch_len - self.stride
        else:
            output_len = (n_patches - 1) * self.stride + patch_len

        # Initialize output and counts
        output = torch.zeros(B, nvars, output_len, device=patches.device, dtype=patches.dtype)
        counts = torch.zeros(B, nvars, output_len, device=patches.device, dtype=patches.dtype)

        # Accumulate overlapping regions
        for i in range(n_patches):
            start = i * self.stride
            end = start + patch_len
            if end > output_len:
                end = output_len
                patch_slice = patches[:, :, i, :end-start]
            else:
                patch_slice = patches[:, :, i, :]

            output[:, :, start:end] += patch_slice
            counts[:, :, start:end] += 1

        # Weighted average
        output = output / counts.clamp(min=1)

        return output

    def forward(self, x, y=None):
        """
        x: [B, seq_len, nvars] input sequence
        y: [B, label_len + pred_len, nvars] target sequence (provided during training)

        returns:
        - Training: [B, pred_len, nvars] prediction (for MSE loss)
        - Inference: [B, pred_len, nvars] prediction
        """
        B, seq_len, nvars = x.shape
        device = x.device

        # RevIN normalization
        if self.revin:
            x = self.revin_layer(x, 'norm')

        # x: [B, seq_len, nvars] -> [B, nvars, seq_len]
        x = x.permute(0, 2, 1)

        # ============ ENCODER ============
        # Patchify input
        input_patches = self.patchify(x, self.n_patches_in)

        # Reshape for channel-independent: [B*nvars, n_patches_in, patch_len]
        input_patches_flat = input_patches.reshape(B * nvars, self.n_patches_in, self.patch_len)

        # Patch embedding
        src_embedded = self.patch_embedding(input_patches_flat)

        src_embedded = self.pos_encoder(src_embedded)

        # Encode
        memory = self.encoder(src_embedded)

        # ============ DECODER ============
        if self.training and y is not None:
            # -------- Training Mode: Teacher Forcing --------
            # Take last pred_len part
            y = y[:, -self.pred_len:, :]

            if self.revin:
                y = self.revin_layer(y, 'norm')

            y = y.permute(0, 2, 1)

            # Patchify target
            target_patches = self.patchify(y, self.n_patches_out)

            target_patches_flat = target_patches.reshape(B * nvars, self.n_patches_out, self.patch_len)

            # Embed target patches
            tgt_embedded = self.patch_embedding(target_patches_flat)

            # Shift right: prepend BOS, remove last
            bos = self.bos_embedding.expand(B * nvars, 1, self.d_model)
            tgt_embedded = torch.cat([bos, tgt_embedded[:, :-1, :]], dim=1)

            tgt_embedded = self.pos_decoder(tgt_embedded)

            # Causal mask
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(self.n_patches_out).to(device)

            # Decode
            decoder_out = self.decoder(tgt_embedded, memory, tgt_mask=tgt_mask)

            # Predict patches
            if self.individual:
                decoder_out = decoder_out.reshape(B, nvars, self.n_patches_out, self.d_model)
                predicted_patches = []
                for i in range(nvars):
                    pred = self.output_heads[i](decoder_out[:, i, :, :])
                    predicted_patches.append(pred)
                predicted_patches = torch.stack(predicted_patches, dim=1)
            else:
                predicted_patches = self.output_head(decoder_out)
                predicted_patches = predicted_patches.reshape(B, nvars, self.n_patches_out, self.patch_len)

            # Unpatchify
            output = self.unpatchify(predicted_patches)

            output = output.permute(0, 2, 1)

            # RevIN denormalization
            if self.revin:
                output = self.revin_layer(output, 'denorm')

            return output

        else:
            # -------- Inference Mode: Autoregressive Generation --------
            bos = self.bos_embedding.expand(B * nvars, 1, self.d_model)
            current_embedded = bos

            predicted_patches_list = []

            for step in range(self.n_patches_out):
                # Apply positional encoding
                tgt_with_pos = self.pos_decoder(current_embedded)

                # Causal mask
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(step + 1).to(device)

                # Decode
                decoder_out = self.decoder(tgt_with_pos, memory, tgt_mask=tgt_mask)

                # Predict next patch (take last position)
                next_hidden = decoder_out[:, -1:, :]

                if self.individual:
                    next_hidden_reshaped = next_hidden.reshape(B, nvars, 1, self.d_model)
                    next_patches = []
                    for i in range(nvars):
                        pred = self.output_heads[i](next_hidden_reshaped[:, i, :, :])
                        next_patches.append(pred)
                    next_patch = torch.stack(next_patches, dim=1)
                    next_patch_flat = next_patch.reshape(B * nvars, 1, self.patch_len)
                else:
                    next_patch_flat = self.output_head(next_hidden)

                predicted_patches_list.append(next_patch_flat)

                # Embed the predicted patch for next iteration
                next_embedded = self.patch_embedding(next_patch_flat)

                # Append to sequence
                current_embedded = torch.cat([current_embedded, next_embedded], dim=1)

            # Concatenate all predicted patches
            predicted_patches = torch.cat(predicted_patches_list, dim=1)

            predicted_patches = predicted_patches.reshape(B, nvars, self.n_patches_out, self.patch_len)

            # Unpatchify
            output = self.unpatchify(predicted_patches)

            output = output.permute(0, 2, 1)

            # RevIN denormalization
            if self.revin:
                output = self.revin_layer(output, 'denorm')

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
