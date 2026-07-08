/home/nithira/lora-video/ltx-video/conda/bin/python /home/nithira/lora-video/ltx-video/decode_latent.py \
    --ckpt_path /home/nithira/.cache/huggingface/hub/models--Lightricks--LTX-Video/snapshots/8984fa25007f376c1a299016d0957a37a2f797bb/ltxv-13b-0.9.8-distilled.safetensors \
    --latent_path latent.pt \
    --output_path decoded_output.mp4 \
    "$@"

