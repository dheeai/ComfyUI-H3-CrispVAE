"""ComfyUI nodes for MiniMax-H3 CrispVAE. Importable without ComfyUI (for tests): every `comfy` use has a fallback."""
import logging
import os

import torch

if __package__:                                          # imported by ComfyUI as a custom_nodes package
    from .crispvae import ENCODER_PREFIXES, decode_latent, load_crispvae
else:                                                    # imported top-level, with this folder on sys.path
    from crispvae import ENCODER_PREFIXES, decode_latent, load_crispvae

try:
    import folder_paths
except ImportError:
    folder_paths = None
try:
    import comfy.model_management as model_management
except ImportError:
    model_management = None
try:                                                     # native INT8 + ModelPatcher path, ComfyUI only
    if __package__:
        from .comfy_fast import load_comfy_crispvae
    else:
        from comfy_fast import load_comfy_crispvae
except (ImportError, AttributeError) as e:               # AttributeError: a ComfyUI without the Sol-H3-VAE decoder
    load_comfy_crispvae = None
    if model_management is not None:
        logging.warning("CrispVAE: native ComfyUI path unavailable (%s); using plain PyTorch.", e)

CATEGORY = "MiniMax-H3/CrispVAE"
DECODE_VRAM_BYTES = 8 * 1024 ** 3      # asked of ComfyUI before decoding, so other models get moved out first


ENCODE_FILE = "minimax_h3_crispvae_enc_int8_convrot.safetensors"


def _default_device():
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_encoder_vae(path):
    """ComfyUI's own H3 VAE built from only the encoder tensors of an all-in-one file, so encoding is exactly stock
    ComfyUI and no second decoder is allocated. None for a decoder-only file, or outside ComfyUI."""
    if model_management is None:
        return None
    import comfy.sd
    import comfy.utils

    sd = comfy.utils.load_torch_file(path)
    if "encoder.conv_in.weight" not in sd:
        return None
    vae = comfy.sd.VAE(sd={k: v for k, v in sd.items() if k.split(".")[0] in ENCODER_PREFIXES})
    vae.throw_exception_if_invalid()
    return vae


class CrispVAEWrapper:
    """Quacks like ComfyUI's VAE, so the stock encode, decode and H3 conditioning nodes accept it. Decoding is
    CrispVAE: `decoder_vae` (a comfy.sd.VAE with native INT8 and ModelPatcher memory management) inside ComfyUI, else
    the plain-PyTorch `model` (weights on the CPU between decodes). Encoding, and every encoder-side attribute, is
    ComfyUI's own H3 VAE (`encoder_vae`), present only when the file holds the encoder."""

    def __init__(self, model=None, device=None, encoder_vae=None, decoder_vae=None):
        if model is None and decoder_vae is None:
            raise ValueError("CrispVAEWrapper needs a model or a decoder_vae")
        self.model = model
        self.device = torch.device(device) if device is not None else _default_device()
        self._enc_vae = encoder_vae
        self._dec_vae = decoder_vae

    def __getattr__(self, name):
        """Reached only for names not defined here: latent_channels, downscale_ratio, spacial_compression_encode...
        The encoder VAE answers first; the decoder VAE covers the rest."""
        if not name.startswith("__"):
            for vae in (self.__dict__.get("_enc_vae"), self.__dict__.get("_dec_vae")):
                if vae is not None and hasattr(vae, name):
                    return getattr(vae, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _encoder(self):
        if self._enc_vae is None:
            raise NotImplementedError(f"This CrispVAE can only decode. To encode, load {ENCODE_FILE} (it holds the "
                                      "H3 encoder) with 'Load MiniMax-H3 CrispVAE' inside ComfyUI.")
        return self._enc_vae

    def encode(self, pixel_samples):
        return self._encoder().encode(pixel_samples)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        return self._encoder().encode_tiled(pixel_samples, *args, **kwargs)

    def get_sd(self):
        raise NotImplementedError("CrispVAE cannot be re-saved from ComfyUI: copy the .safetensors file instead.")

    def clone(self):
        if self._enc_vae is None and self._dec_vae is None:
            return self                                  # nothing here is patched per copy
        enc, dec = (v.clone() if hasattr(v, "clone") else v for v in (self._enc_vae, self._dec_vae))
        return CrispVAEWrapper(self.model, self.device, encoder_vae=enc, decoder_vae=dec)

    def throw_exception_if_invalid(self):
        pass

    def decode(self, samples_in, vae_options=None):
        """[B,24,T,H,W] -> [B,F,16H,16W,3] float32 CPU in [0,1], the same layout as ComfyUI's video VAE.decode."""
        if getattr(samples_in, "is_nested", False):
            samples_in = samples_in.unbind()[0]          # joint video+audio latent: video comes first
        if self._dec_vae is not None:
            return self._dec_vae.decode(samples_in, vae_options=vae_options or {})
        on_block = None
        if model_management is not None:
            on_block = model_management.throw_exception_if_processing_interrupted
            if self.device.type == "cuda":
                model_management.free_memory(DECODE_VRAM_BYTES, self.device)
        try:
            self.model.to(self.device)
            return decode_latent(self.model, samples_in, on_block=on_block)
        finally:
            self.model.to("cpu")
            self.model._geo.clear()                      # cached index tables hold device tensors
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def decode_tiled(self, samples_in, *args, **kwargs):
        """The decoder already streams block by block; tile settings are ignored."""
        return self.decode(samples_in)

    def spacial_compression_decode(self):
        return 16

    def temporal_compression_decode(self):
        return 4


def _vae_files():
    names = []
    if folder_paths is not None:
        names = [n for n in folder_paths.get_filename_list("vae") if n.endswith(".safetensors")]
    return sorted(names, key=lambda n: ("crispvae_enc" not in n.lower(), "crispvae" not in n.lower(), n)) or [ENCODE_FILE]


class MiniMaxH3CrispVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (_vae_files(),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Loads MiniMax-H3 CrispVAE (bf16 or int8). The 'enc' files also encode, so one loader serves "
                   "I2V / FL2V / Ref2V and decoding.")

    def load(self, vae_name):
        if folder_paths is not None:
            path = folder_paths.get_full_path("vae", vae_name)
            if path is None:
                raise FileNotFoundError(f"{vae_name} is not in ComfyUI's models/vae folder")
        else:
            path = vae_name
        # comfy_kitchen's INT8 kernels only accelerate "cuda" (ROCm reports "cuda" too), and ComfyUI's INT8 tensors fail
        # on a repeat decode under --cpu, so anything else takes the plain-PyTorch path.
        if load_comfy_crispvae is not None and (_default_device().type == "cuda"
                                                or os.environ.get("CRISPVAE_FORCE_COMFY_FAST") == "1"):
            dec_vae, enc_vae = load_comfy_crispvae(path)
            return (CrispVAEWrapper(encoder_vae=enc_vae, decoder_vae=dec_vae),)
        model = load_crispvae(path, device="cpu", dtype=torch.bfloat16)
        return (CrispVAEWrapper(model, encoder_vae=_build_encoder_vae(path)),)


class MiniMaxH3CrispVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "samples": ("LATENT",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Decodes MiniMax-H3 video latents to frames with CrispVAE."

    def decode(self, vae, samples):
        if not isinstance(vae, CrispVAEWrapper):
            raise TypeError("connect the output of 'Load MiniMax-H3 CrispVAE' to this node")
        images = vae.decode(samples["samples"])
        return (images.reshape(-1, *images.shape[-3:]),)


NODE_CLASS_MAPPINGS = {"MiniMaxH3CrispVAELoader": MiniMaxH3CrispVAELoader, "MiniMaxH3CrispVAEDecode": MiniMaxH3CrispVAEDecode}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3CrispVAELoader": "Load MiniMax-H3 CrispVAE",
                              "MiniMaxH3CrispVAEDecode": "MiniMax-H3 CrispVAE Decode"}
