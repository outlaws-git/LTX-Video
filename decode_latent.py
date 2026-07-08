#!/usr/bin/env python3
"""
Decode a saved latent tensor (latent.pt) through the LTX-Video VAE and save as a video.

Usage:
    python decode_latent.py \
        --latent_path latent.pt \
        --ckpt_path ltxv-13b-0.9.8-distilled.safetensors \
        --output_path decoded_output.mp4 \
        --frame_rate 30

The latent.pt should be in the shape produced by the generation pipeline just before
VAE decode: (batch, channels, frames, height, width).
"""

import argparse
import os
from pathlib import Path

import imageio
import numpy as np
import torch

from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
from ltx_video.models.autoencoders.vae_encode import vae_decode


# ── helpers ───────────────────────────────────────────────────────────────────

def tone_map_latents(latents: torch.Tensor, compression: float) -> torch.Tensor:
    """Sigmoid-based tone-mapping identical to LTXVideoPipeline.tone_map_latents."""
    if not (0 <= compression <= 1):
        raise ValueError("compression must be in [0, 1]")
    scale_factor = compression * 0.75
    abs_latents = torch.abs(latents)
    sigmoid_term = torch.sigmoid(4.0 * scale_factor * (abs_latents - 1.0))
    scales = 1.0 - 0.8 * scale_factor * sigmoid_term
    return latents * scales


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Decode LTX-Video latents to video")
    parser.add_argument(
        "--latent_path",
        type=str,
        default="latent.pt",
        help="Path to the saved latent tensor (.pt file)",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to the LTX-Video .safetensors checkpoint (used to load the VAE)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="decoded_output.mp4",
        help="Path for the output video file (.mp4) or image (.png for single frame)",
    )
    parser.add_argument(
        "--frame_rate",
        type=int,
        default=30,
        help="Frame rate for the output video",
    )
    parser.add_argument(
        "--decode_timestep",
        type=float,
        default=0.05,
        help="Decode timestep for VAE decoders with timestep conditioning (default: 0.05)",
    )
    parser.add_argument(
        "--decode_noise_scale",
        type=float,
        default=None,
        help="Noise scale for timestep-conditioned decode. Defaults to decode_timestep value.",
    )
    parser.add_argument(
        "--tone_map_compression",
        type=float,
        default=0.0,
        help=(
            "Tone-mapping compression strength in [0, 1]. "
            "Set to 0.6 to match the second-pass of ltxv-13b-0.9.8-distilled. "
            "0.0 = no tone-mapping (default)."
        ),
    )
    parser.add_argument(
        "--vae_per_channel_normalize",
        action="store_true",
        default=True,
        help="Use per-channel normalisation (matches vae_per_channel_normalize=True in pipeline)",
    )
    parser.add_argument(
        "--no_vae_per_channel_normalize",
        dest="vae_per_channel_normalize",
        action="store_false",
        help="Disable per-channel normalisation",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    # ── Load latent ─────────────────────────────────────────────────────────
    print(f"Loading latent from: {args.latent_path}")
    latents = torch.load(args.latent_path, map_location="cpu")

    # Accept both plain tensors and dicts (e.g. {"latents": tensor})
    if isinstance(latents, dict):
        key = next(iter(latents))
        print(f"  Latent dict – using key '{key}'")
        latents = latents[key]

    print(f"  Latent shape : {latents.shape}")
    print(f"  Latent dtype : {latents.dtype}")

    # Expect (B, C, F, H, W) – add batch dim if missing
    if latents.dim() == 4:
        latents = latents.unsqueeze(0)
        print("  Added batch dimension -> shape:", latents.shape)

    # ── Load VAE ─────────────────────────────────────────────────────────────
    print(f"\nLoading VAE from checkpoint: {args.ckpt_path}")
    assert os.path.exists(args.ckpt_path), f"Checkpoint not found: {args.ckpt_path}"
    vae = CausalVideoAutoencoder.from_pretrained(args.ckpt_path)
    vae = vae.to(device).to(torch.bfloat16)
    vae.eval()
    print("  VAE loaded and set to eval mode.")

    # ── Apply tone-mapping (optional) ────────────────────────────────────────
    if args.tone_map_compression > 0.0:
        print(f"\nApplying tone-mapping (compression={args.tone_map_compression})")
        latents = tone_map_latents(latents, args.tone_map_compression)

    # ── Timestep conditioning noise ──────────────────────────────────────────
    decode_timestep = None
    if vae.decoder.timestep_conditioning:
        print("\nVAE decoder has timestep conditioning – adding decode noise.")
        noise = torch.randn_like(latents)

        dt = args.decode_timestep
        dns = args.decode_noise_scale if args.decode_noise_scale is not None else dt

        dt_tensor = torch.tensor([dt] * latents.shape[0]).to(latents.device)
        dns_tensor = (
            torch.tensor([dns] * latents.shape[0])
            .to(latents.device)[:, None, None, None, None]
        )
        latents = latents * (1 - dns_tensor) + noise * dns_tensor
        decode_timestep = dt_tensor
        print(f"  decode_timestep={dt}  decode_noise_scale={dns}")
    else:
        print("\nVAE decoder does not use timestep conditioning.")

    # ── Decode ───────────────────────────────────────────────────────────────
    print("\nDecoding latents through VAE ...")
    latents = latents.to(device)
    if decode_timestep is not None:
        decode_timestep = decode_timestep.to(device)

    with torch.no_grad():
        images = vae_decode(
            latents,
            vae,
            is_video=True,
            vae_per_channel_normalize=args.vae_per_channel_normalize,
            timestep=decode_timestep,
        )

    print(f"  Decoded shape: {images.shape}  dtype: {images.dtype}")

    # ── Post-process & save ──────────────────────────────────────────────────
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i in range(images.shape[0]):
        # (B, C, F, H, W) -> (F, H, W, C) in float32 [0, 1]
        video_np = images[i].permute(1, 2, 3, 0).cpu().float().numpy()
        video_np = np.clip(video_np, 0.0, 1.0)
        video_np = (video_np * 255).astype(np.uint8)

        num_frames, height, width = video_np.shape[:3]
        suffix = f"_{i}" if images.shape[0] > 1 else ""

        if num_frames == 1:
            # Single image
            img_path = output_path.with_stem(output_path.stem + suffix).with_suffix(".png")
            imageio.imwrite(str(img_path), video_np[0])
            print(f"  Saved image [{i}]: {img_path}")
        else:
            vid_path = output_path.with_stem(output_path.stem + suffix)
            with imageio.get_writer(str(vid_path), fps=args.frame_rate) as writer:
                for frame in video_np:
                    writer.append_data(frame)
            print(f"  Saved video [{i}]: {vid_path}  ({num_frames} frames @ {args.frame_rate} fps)")

    print("\nDone.")


if __name__ == "__main__":
    main()
