# ComfyUI-H3-CrispVAE

A fast, crisp video decoder for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) latents, as ComfyUI nodes with no
extra dependencies.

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
- Inside ComfyUI, the decoder runs on ComfyUI's own Sol-H3-VAE transformer blocks: the INT8 files stay INT8
  (`comfy_kitchen` ConvRot-256) and memory is managed by ComfyUI's model patcher like any other VAE. Outside ComfyUI, on a
  ComfyUI without the Sol-H3-VAE decoder, or without a CUDA / ROCm GPU (for example `--cpu`), it falls back to plain PyTorch, where INT8 files are expanded to BF16.

Adding this to ComfyUI or another node pack? See [NATIVE_INTEGRATION.md](NATIVE_INTEGRATION.md).

## Timings (v0.3.0)

1280×736, NVIDIA GeForce RTX 5090, PyTorch 2.13.0+cu130, ComfyUI with DynamicVRAM (`CoreModelPatcher`). Decode only; warm is the median of 3 warm runs.

| clip | CrispVAE v0.3.0, ComfyUI INT8: warm (cold) | peak VRAM added | stock 36L H3 VAE, ComfyUI INT8: warm (cold) | peak VRAM added | CrispVAE plain PyTorch BF16 | peak VRAM added |
|---|---:|---:|---:|---:|---:|---:|
| 5 s (124 frames) | **2.08 s** (2.40 s), 59.8 fps | 4.7 GiB | 4.95 s (5.47 s) | 3.3 GiB | 4.72 s | 6.1 GiB |
| 12 s (294 frames) | **4.87 s** (5.23 s), 60.4 fps | 5.5 GiB | 12.10 s (12.25 s) | 3.3 GiB | 10.02 s | 7.1 GiB |
| 15 s (362 frames) | **6.02 s** (6.13 s), 60.2 fps | 5.8 GiB | 15.03 s (15.25 s) | 3.4 GiB | 12.16 s | 7.4 GiB |

- The stock column is ComfyUI's `comfy_kitchen` INT8 decoder, spatially and temporally tiled. Unquantized FP16 stock 36-layer
  decode is about 29 s for 15 s.
- The plain PyTorch column is the fallback (standalone Python, outside ComfyUI), with INT8 expanded to BF16.
- Of CrispVAE's peak VRAM, 1.56 GiB is the INT8/BF16 decoder weights and 3.2 / 3.9 / 4.2 GiB is activations (5 / 12 / 15 s).

**Why CrispVAE uses 4.7–5.8 GiB against stock INT8's 3.3–3.4 GiB:** stock 36L decodes 256×256 × 17-frame tiles, whereas CrispVAE (like Sol-H3-VAE) decodes the whole clip untiled in one pass, holding the clip's `[T×H×W, 2048]` BF16 token stream in VRAM, which avoids tile blending and overlap recomputation and makes the 15 s decode 2.5× faster than stock INT8, with decoder weights of 1.56 GiB and no extra `pip` dependencies.

Parity: the v0.3.0 ComfyUI INT8 decode matches plain PyTorch BF16 CrispVAE at 55.4–56.6 dB PSNR on three clips and a `T=1` still (99% of pixels within 1.4 / 255), and `.encode()` / `.encode_tiled()` match stock ComfyUI **Load VAE** bit for bit (max difference 0.0).

Other GPUs are untested.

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
