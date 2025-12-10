import os
from types import SimpleNamespace

import torch

# Make sure we can import the supervised models package from repo root.
import sys

repo_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(repo_dir, "PatchTST_supervised"))

from models.ClusterOffsetPatchTST import Model  # noqa: E402


def build_dummy_cfg():
    """Assemble a minimal config namespace expected by ClusterOffsetPatchTST."""
    return SimpleNamespace(
        # PatchTST encoder args
        enc_in=1,
        seq_len=96,
        pred_len=96,
        e_layers=2,
        n_heads=8,
        d_model=128,
        d_ff=256,
        dropout=0.1,
        fc_dropout=0.1,
        head_dropout=0.0,
        revin=0,
        affine=0,
        subtract_last=0,
        patch_len=16,
        stride=8,
        padding_patch="end",
        activation="gelu",
        # cluster + offset extras
        num_clusters=512,
        lambda_offset=1.0,
        vqvae_embedding_dim=128,
        vqvae_hidden=128,
        vqvae_ckpt=os.path.join(repo_dir, "vqvae_ckpts", "vqvae_best.pt"),
    )


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    torch.manual_seed(0)
    device = get_device()
    cfg = build_dummy_cfg()

    print(f"Using device: {device}")
    print(f"Loading VQ-VAE from {cfg.vqvae_ckpt}")

    model = Model(cfg).to(device)
    model.eval()

    batch_size = 2
    seq_len = cfg.seq_len
    enc_in = cfg.enc_in

    # Fake encoder input and fake future target for loss probing.
    x = torch.randn(batch_size, seq_len, enc_in, device=device)
    y = torch.randn(batch_size, cfg.pred_len, enc_in, device=device)

    with torch.no_grad():
        out, logits, offsets = model(x, return_all=True)

    print("--- Forward pass ---")
    print(f"x shape: {x.shape}")
    print(f"out shape (reconstructed pred window): {out.shape}")
    print(f"logits shape: {logits.shape} (B, C, pred_patches, K)")
    print(f"offsets shape: {offsets.shape} (B, C, pred_patches, patch_len)")
    print(f"cached_centroids shape: {model.cached_centroids.shape}")

    # Inspect a couple of predictions
    pred_ids = logits.argmax(dim=-1)
    print(f"predicted cluster ids (sample[0,0]): {pred_ids[0,0].cpu().numpy()}")

    # Compute supervised dual loss on random target patches to verify flow.
    loss, loss_cls, loss_reg = model.compute_dual_loss(y, logits, offsets)
    print("--- Loss probe (random target) ---")
    print(f"total loss: {loss.item():.4f}")
    print(f"cls loss: {loss_cls.item():.4f}, reg loss: {loss_reg.item():.4f}")


if __name__ == "__main__":
    main()
