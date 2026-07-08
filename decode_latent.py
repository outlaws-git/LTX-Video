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

from diffusers.hooks import apply_group_offloading

from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
from ltx_video.models.autoencoders.vae_encode import vae_decode, get_vae_size_scale_factor


# ── helpers ───────────────────────────────────────────────────────────────

def _blend_v(a: torch.Tensor, b: torch.Tensor, extent: int) -> torch.Tensor:
    """Linear crossfade along the vertical (H) axis."""
    extent = min(a.shape[3], b.shape[3], extent)
    for y in range(extent):
        alpha = y / extent
        b[:, :, :, y, :] = a[:, :, :, -extent + y, :] * (1 - alpha) + b[:, :, :, y, :] * alpha
    return b


def _blend_h(a: torch.Tensor, b: torch.Tensor, extent: int) -> torch.Tensor:
    """Linear crossfade along the horizontal (W) axis."""
    extent = min(a.shape[4], b.shape[4], extent)
    for x in range(extent):
        alpha = x / extent
        b[:, :, :, :, x] = a[:, :, :, :, -extent + x] * (1 - alpha) + b[:, :, :, :, x] * alpha
    return b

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


def decode_with_spatial_tiling(
    latents: torch.Tensor,
    vae,
    tile_pixel_size: int,
    overlap_factor: float,
    vae_per_channel_normalize: bool,
    decode_timestep,
) -> torch.Tensor:
    """
    Manually tile the spatial (H x W) latent dimensions and decode each tile.

    The library's _hw_tiled_decode does NOT pass `timestep` to the decoder, causing
    an assertion error when timestep_conditioning=True. This implementation bypasses
    that path entirely: we split the latent, call vae_decode per tile (with correct
    timestep), blend overlapping edges, and stitch the results.
    """
    _, spatial_scale, _ = get_vae_size_scale_factor(vae)
    tile_lat_size = max(1, tile_pixel_size // spatial_scale)
    latent_step = max(1, int(tile_lat_size * (1 - overlap_factor)))
    blend_px = int(tile_pixel_size * overlap_factor)
    keep_px = tile_pixel_size - blend_px

    H_lat, W_lat = latents.shape[3], latents.shape[4]
    rows = []
    row_idx = 0
    for i in range(0, H_lat, latent_step):
        row = []
        col_idx = 0
        for j in range(0, W_lat, latent_step):
            tile_lat = latents[:, :, :,
                               i : i + tile_lat_size,
                               j : j + tile_lat_size]
            print(f"    HW tile ({row_idx},{col_idx}): latent [{i}:{i+tile_lat_size}, {j}:{j+tile_lat_size}]")
            tile_px = vae_decode(
                tile_lat, vae, is_video=True,
                vae_per_channel_normalize=vae_per_channel_normalize,
                timestep=decode_timestep,
            ).cpu()
            row.append(tile_px)
            col_idx += 1
        rows.append(row)
        row_idx += 1

    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend_v(rows[i - 1][j], tile, blend_px)
            if j > 0:
                tile = _blend_h(row[j - 1], tile, blend_px)
            result_row.append(tile[:, :, :, :keep_px, :keep_px])
        result_rows.append(torch.cat(result_row, dim=4))
    return torch.cat(result_rows, dim=3)


def decode_with_temporal_tiling(
    latents: torch.Tensor,
    vae,
    chunk_size: int,
    vae_per_channel_normalize: bool,
    decode_timestep,
) -> torch.Tensor:
    """
    Decode latents in temporal chunks to reduce peak VRAM.

    The library's enable_z_tiling() accesses encoder.patch_size_t which does not
    exist on this encoder. We split the temporal axis into chunks of `chunk_size`
    latent frames, decode each independently, and concatenate.

    Note: chunk boundaries are decoded independently so there may be slight
    discontinuities at seams. Use a larger chunk_size to minimise this.
    """
    num_latent_frames = latents.shape[2]
    chunks = []
    start = 0
    chunk_idx = 0
    while start < num_latent_frames:
        end = min(start + chunk_size, num_latent_frames)
        chunk = latents[:, :, start:end, :, :]
        chunk_idx += 1
        print(f"    Temporal chunk {chunk_idx}: latent frames [{start}:{end}]")
        chunk_images = vae_decode(
            chunk, vae, is_video=True,
            vae_per_channel_normalize=vae_per_channel_normalize,
            timestep=decode_timestep,
        )
        chunks.append(chunk_images.cpu())
        start = end
    return torch.cat(chunks, dim=2)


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
    parser.add_argument(
        "--offload",
        action="store_true",
        default=False,
        help=(
            "Enable CPU offloading for the VAE decoder. Leaf-level modules are streamed "
            "to GPU one at a time, reducing peak VRAM at the cost of slightly more time."
        ),
    )
    parser.add_argument(
        "--tile_hw",
        action="store_true",
        default=False,
        help=(
            "Enable spatial (height/width) tiling during VAE decode. "
            "Splits the spatial latent into overlapping tiles and blends seams. "
            "Reduces peak VRAM for large resolutions."
        ),
    )
    parser.add_argument(
        "--tile_hw_size",
        type=int,
        default=512,
        help="Spatial tile size in pixels (default: 512). Used when --tile_hw is set.",
    )
    parser.add_argument(
        "--tile_z",
        type=int,
        default=0,
        metavar="Z_SAMPLE_SIZE",
        help=(
            "Enable temporal tiling during VAE decode, splitting the frame axis into chunks "
            "of this size. Must be a multiple of 8 (e.g. 8, 16, 24). "
            "0 = disabled (default)."
        ),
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
    vae = CausalVideoAutoencoder.from_pretrained(args.ckpt_path, torch_dtype=torch.bfloat16)
    vae.eval()

    if args.offload and device == "cuda":
        # Keep VAE weights on CPU; stream each leaf module to GPU just-in-time.
        # Matches the technique used for the transformer in the main pipeline.
        print("  Applying leaf-level CPU offloading to VAE (low VRAM mode).")
        apply_group_offloading(
            vae,
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    else:
        vae = vae.to(device)

    print("  VAE loaded and set to eval mode.")

    # ── Tiling ───────────────────────────────────────────────────────────────
    # NOTE: We do NOT call vae.enable_hw_tiling() because the library's
    # _hw_tiled_decode() drops the `timestep` arg, breaking timestep-conditioned
    # decoders. Spatial tiling is handled manually in decode_with_spatial_tiling().
    if args.tile_hw:
        print(f"  Spatial (HW) tiling enabled  (tile_size={args.tile_hw_size}px, overlap=25%).")
    if args.tile_z > 0:
        if args.tile_z % 8 != 0:
            raise ValueError(f"--tile_z must be a multiple of 8, got {args.tile_z}")
        print(f"  Temporal (Z) tiling enabled  (chunk_size={args.tile_z} latent frames).")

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

    # vae.std_of_means / mean_of_means are plain buffers – they are NOT moved by
    # group offloading (only leaf nn.Modules are streamed). Move them explicitly
    # so un_normalize_latents can operate on the same device as the latents.
    if hasattr(vae, "std_of_means"):
        vae.std_of_means = vae.std_of_means.to(device)
    if hasattr(vae, "mean_of_means"):
        vae.mean_of_means = vae.mean_of_means.to(device)

    with torch.no_grad():
        if args.tile_hw and args.tile_z > 0:
            # Both spatial and temporal tiling: iterate temporal chunks, then tile spatially
            print(f"  Decoding with spatial+temporal tiling "
                  f"(tile_hw={args.tile_hw_size}px, tile_z={args.tile_z} latent frames) ...")
            temporal_chunks = []
            start, chunk_idx = 0, 0
            num_latent_frames = latents.shape[2]
            while start < num_latent_frames:
                end = min(start + args.tile_z, num_latent_frames)
                chunk = latents[:, :, start:end, :, :]
                chunk_idx += 1
                print(f"  Temporal chunk {chunk_idx}: latent frames [{start}:{end}]")
                chunk_decoded = decode_with_spatial_tiling(
                    chunk, vae,
                    tile_pixel_size=args.tile_hw_size,
                    overlap_factor=0.25,
                    vae_per_channel_normalize=args.vae_per_channel_normalize,
                    decode_timestep=decode_timestep,
                )
                temporal_chunks.append(chunk_decoded.cpu())
                start = end
            images = torch.cat(temporal_chunks, dim=2)
        elif args.tile_hw:
            print(f"  Decoding with spatial tiling (tile_size={args.tile_hw_size}px) ...")
            images = decode_with_spatial_tiling(
                latents, vae,
                tile_pixel_size=args.tile_hw_size,
                overlap_factor=0.25,
                vae_per_channel_normalize=args.vae_per_channel_normalize,
                decode_timestep=decode_timestep,
            )
        elif args.tile_z > 0:
            print(f"  Decoding in temporal chunks of {args.tile_z} latent frames ...")
            images = decode_with_temporal_tiling(
                latents, vae,
                chunk_size=args.tile_z,
                vae_per_channel_normalize=args.vae_per_channel_normalize,
                decode_timestep=decode_timestep,
            )
        else:
            images = vae_decode(
                latents, vae, is_video=True,
                vae_per_channel_normalize=args.vae_per_channel_normalize,
                timestep=decode_timestep,
            )

    print(f"  Decoded shape: {images.shape}  dtype: {images.dtype}")

    # ── Post-process & save ──────────────────────────────────────────────────
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i in range(images.shape[0]):
        num_frames = images.shape[2]
        suffix = f"_{i}" if images.shape[0] > 1 else ""

        if num_frames == 1:
            # Single image – small enough to hold in memory
            # VAE output [-1,1] → [0,1] (matches VaeImageProcessor.denormalize)
            frame_np = images[i, :, 0, :, :].permute(1, 2, 0).cpu().float().numpy()
            frame_np = np.clip(frame_np * 0.5 + 0.5, 0.0, 1.0)
            frame_np = (frame_np * 255).astype(np.uint8)
            img_path = output_path.with_stem(output_path.stem + suffix).with_suffix(".png")
            imageio.imwrite(str(img_path), frame_np)
            print(f"  Saved image [{i}]: {img_path}")
        else:
            # Stream frame-by-frame to avoid materializing the full video in RAM.
            # At 960×1664 each frame is ~5 MB as float32 – manageable.
            vid_path = output_path.with_stem(output_path.stem + suffix)
            print(f"  Writing {num_frames} frames to {vid_path} ...")
            with imageio.get_writer(str(vid_path), fps=args.frame_rate) as writer:
                for f in range(num_frames):
                    # (C, H, W) → (H, W, C), float32, then denorm [-1,1]→[0,1]
                    frame_np = images[i, :, f, :, :].permute(1, 2, 0).cpu().float().numpy()
                    frame_np = np.clip(frame_np * 0.5 + 0.5, 0.0, 1.0)
                    frame_np = (frame_np * 255).astype(np.uint8)
                    writer.append_data(frame_np)
            print(f"  Saved video [{i}]: {vid_path}  ({num_frames} frames @ {args.frame_rate} fps)")

    # Free the decoded tensor now that saving is done
    del images

    print("\nDone.")


if __name__ == "__main__":
    main()
