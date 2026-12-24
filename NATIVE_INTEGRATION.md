# Native integration notes (for ComfyUI core and custom-node maintainers)

This is what is inside `minimax_h3_crispvae_enc_{int8_convrot,bf16}.safetensors`, and what it takes to run it without
this node.

## What already works

The layout is the merged Sol-H3-VAE one that `comfy/sd.py` already detects (`"blocks.0.scale1" in sd and
"x_embedder.weight" in sd`): decoder tensors are unprefixed, and `sd.py` prefixes everything except `encoder`,
`quant_conv`, `post_quant_conv`, `latents_mean` and `latents_std` with `decoder.`. `post_quant_conv.weight` is
`Conv3d`-shaped. So `sd.py` needs **no change**, and stock **Load VAE** builds
`MiniMaxH3VideoVAE(noncausal_decoder=True)` from the file today. Encoding is exactly the stock H3 VAE (tested:
max |difference| 0.0).

**What does not work yet:** `NonCausalViT3DDecoder` has no anchor or detail head, so it loads with
`strict=False`, leaves those tensors unused and decodes *without them*, with no warning at the default log level.
The result is plausible but is not CrispVAE (43.4 dB PSNR from the CrispVAE decode on our test frames).

## Tensors

| prefix | dtype | what |
|---|---|---|
| `encoder.*`, `quant_conv.*` | F32 | base MiniMax-H3 video VAE encoder, bit for bit |
| `latents_mean`, `latents_std` | F32 `[24]` | H3 latent statistics |
| `post_quant_conv.weight` / `.bias` | BF16 `[24,24,1,1,1]` / `[24]` | |
| `x_embedder.*`, `register_tokens`, `blocks.0..23.*`, `norm_out.*`, `proj_out.*` | BF16 / F32 norms and scales | Sol-H3-VAE decoder layout, retrained |
| `anchor.{k_proj,query,proj,convs.0..2,norms.0..2}` | BF16, F32 `query` and `norms` | **new:** clip-wide content anchor |
| `tap_gate.0..1.*`, `tap_up.0..1.*` | BF16 | **new:** the anchor's two injection points |
| `detail.*` | BF16, F32 norms and `tdw.w` | **new:** detail head |

In the int8 file, `blocks.*.{attn.to_qkv,attn.to_out,ff.w1,ff.w2}.weight` are I8 ConvRot-256 with `.weight_scale`
(F32 `[rows,1]`) and the usual `.comfy_quant` marker, so `comfy.ops.mixed_precision_ops` reads them as is.

`__metadata__`: `tela.arch=h3_perceiver_fast_vae`, `tela.num_layers=24`, `tela.tap_at=20`, `tela.q_dil=1,1,2,4`,
`tela.f_depth=1`, `tela.use_anchor=1`, `tela.use_detail=1`, `tela.has_encoder=1`.

## What to add to the decoder

[`comfy_fast.py`](comfy_fast.py) does this as a subclass of ComfyUI's `NonCausalViT3DDecoder`.

The reference is [`crispvae.py`](crispvae.py): `ContentAnchor2D`, `DetailHead` (with `DenseResBlock`, `DWResBlock`,
`TemporalMix`, `DWTemporal`), `_tap` and `_decode_tokens`. The backbone geometry (windows, shifts, registers, rope,
trimming) is the one `NonCausalViT3DDecoder` already has.

1. **Anchor**, once per clip, from the normalised latent. Embed it like the decoder input (denormalise,
   `post_quant_conv`, `x_embedder`). Per spatial position, concatenate over time: the mean, the standard deviation and a
   4-head learned-query attention pool. Then `proj` to 512 channels and apply 3 blocks of
   `a + silu(GroupNorm32(conv3x3(a)))`.
2. **Two taps**, on the spatial tokens only (not the global tokens):
   `h += tap_up[i](sigmoid(tap_gate[i](cat(h, a))) * a)`. `i=0` runs before block `tap_at` (20); `i=1` runs after the
   last block, before `norm_out`.
3. **Detail head**, per 5-latent block, after trimming the first 3 frames: with `u = norm_out(tokens)`,
   `base = unpatchify(proj_out(u))` and `q = unpatchify(detail.detail_in(u))` (48 channels, patch 4×4×4). Then
   `rgb = base + detail(q, base)`, followed by the usual ImageNet de-normalisation and clamp.
4. The detail head's temporal convolutions are **causal and carry state across blocks** (the last 2 input frames of
   each), starting from a repeat of the first frame. Dropping the state at block borders changes the output.

A file without `anchor.query` is a plain Sol-H3-VAE decoder, which is a simple way to switch the heads on.
