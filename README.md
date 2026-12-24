# ComfyUI-H3-CrispVAE

A fast, crisp video decoder for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) latents, as ComfyUI nodes in
plain PyTorch.

**Weights and visual comparisons: <https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE>**

**One file, one VAE loader node for both encoding (I2V / FL2V / Ref2V) and CrispVAE decoding.** Download one of these into
`ComfyUI/models/vae/`:

| file | size | holds |
|---|---|---|
| [`minimax_h3_crispvae_enc_int8_convrot.safetensors`](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/resolve/main/minimax_h3_crispvae_enc_int8_convrot.safetensors) **(recommended)** | 2.23 GiB | H3 encoder + CrispVAE decoder |
| [`minimax_h3_crispvae_enc_bf16.safetensors`](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/resolve/main/minimax_h3_crispvae_enc_bf16.safetensors) | 3.73 GiB | H3 encoder + CrispVAE decoder |
| [`minimax_h3_crispvae_int8_convrot.safetensors`](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/resolve/main/minimax_h3_crispvae_int8_convrot.safetensors) | 1.56 GiB | decoder only |
| [`minimax_h3_crispvae_bf16.safetensors`](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/resolve/main/minimax_h3_crispvae_bf16.safetensors) | 3.05 GiB | decoder only |

## Install

**ComfyUI-Manager:** *Install via Git URL* → `https://github.com/dheeai/ComfyUI-H3-CrispVAE`

**Git:**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dheeai/ComfyUI-H3-CrispVAE.git
```

Restart ComfyUI. There are no extra dependencies: PyTorch and `safetensors` only (no Triton, FlashAttention-4 or QuACK).

## Example workflows

ComfyUI's official MiniMax-H3 templates with one change: the video is decoded by CrispVAE.

| workflow | file |
|---|---|
| Text to video | [`MiniMax-H3_text_to_video_CrispVAE.json`](example_workflows/MiniMax-H3_text_to_video_CrispVAE.json) |
| Image to video | [`MiniMax-H3_image_to_video_CrispVAE.json`](example_workflows/MiniMax-H3_image_to_video_CrispVAE.json) |

Open them from ComfyUI's template browser under **ComfyUI-H3-CrispVAE**, or drag a file onto the canvas. The note on the canvas
links every model file and says which folder it goes in. The stock H3 video VAE is not needed; the audio VAE still is.

## Wiring

1. Add **Load MiniMax-H3 CrispVAE** and pick `minimax_h3_crispvae_enc_int8_convrot.safetensors` (or the BF16 `enc` file).
2. Connect its `VAE` output everywhere a video VAE goes: the MiniMax-H3 image / first-last-frame / reference nodes, **VAE Encode**
   (and Tiled), and **VAE Decode** (or **MiniMax-H3 CrispVAE Decode**).

- Encoding is ComfyUI's own H3 VAE encoder, built from the tensors in the file: latents match the stock **Load VAE** exactly
  (max difference 0.0 on a single 1280×736 frame and on 17 and 22 frames, with and without dynamic VRAM).
- **Do not decode these files with the stock Load VAE.** It opens the `enc` files and encodes correctly, but silently decodes
  without CrispVAE's anchor and detail heads.
- The decoder-only files cannot encode: with those, keep the stock **Load VAE** for encoding.
- Works with joint video+audio nested latents (the video part is decoded) and with `T=1` stills. Audio still needs the H3 audio VAE.
- Tiled-**decode** settings are ignored, since the decoder already streams block by block. Tiled encode works as in stock ComfyUI.
- The INT8 files are expanded to BF16 when loaded. They save download and disk, not VRAM or time.

Adding this to ComfyUI or another node pack? See [NATIVE_INTEGRATION.md](NATIVE_INTEGRATION.md).

## Timings (RTX 5090, ComfyUI / PyTorch BF16, 1280×736)

| clip | decode time | peak VRAM |
|---|---:|---:|
| 5 s (124 frames) | 3.55 s | 5.7 GiB |
| 15 s (362 frames) | 10.39 s | 6.9 GiB |

A complete 5 s node call, including moving the weights to the GPU and back to the CPU, takes 4.65 s.

For comparison, the stock FP16 36-layer H3 video VAE takes about 12–29 s (12.5 s for 5 s is NVIDIA's model card figure
at 768p; about 29 s for 15 s). Tested on an RTX 5090 with PyTorch 2.13; other GPUs are untested.

## Standalone Python

With this folder on `sys.path`:

```python
from crispvae import load_crispvae, decode_latent

model = load_crispvae("minimax_h3_crispvae_enc_int8_convrot.safetensors", device="cuda")
frames = decode_latent(model, z)   # z: [B,24,T,H,W] normalised latents -> [B,F,16H,16W,3] float32 in [0,1], on CPU
```

## License

Code: GPL-3.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). The weights are under the
[MiniMax H3 Community License Agreement](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE/blob/main/LICENSE), which
excludes some territories (including the EU, UK, Republic of Korea and USA); read it before use.
