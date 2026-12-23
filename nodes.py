"""ComfyUI nodes for MiniMax-H3 CrispVAE. Importable without ComfyUI (for tests): every `comfy` use has a fallback."""
import torch

if __package__:                                          # imported by ComfyUI as a custom_nodes package
    from .crispvae import decode_latent, load_crispvae
else:                                                    # imported top-level, with this folder on sys.path
    from crispvae import decode_latent, load_crispvae

try:
    import folder_paths
except ImportError:
    folder_paths = None
try:
    import comfy.model_management as model_management
except ImportError:
    model_management = None

CATEGORY = "MiniMax-H3/CrispVAE"
DECODE_VRAM_BYTES = 8 * 1024 ** 3      # asked of ComfyUI before decoding, so other models get moved out first


def _default_device():
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CrispVAEWrapper:
    """Quacks like ComfyUI's VAE for decoding, so the stock VAE Decode nodes accept it. Decode only: keep the
    regular VAE Loader for anything that encodes. Weights live on the CPU between decodes."""

    def __init__(self, model, device=None):
        self.model = model
        self.device = torch.device(device) if device is not None else _default_device()

    def decode(self, samples_in, vae_options=None):
        """[B,24,T,H,W] -> [B,F,16H,16W,3] float32 CPU in [0,1], the same layout as ComfyUI's video VAE.decode."""
        if getattr(samples_in, "is_nested", False):
            samples_in = samples_in.unbind()[0]          # joint video+audio latent: video comes first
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

    def encode(self, *args, **kwargs):
        raise NotImplementedError("CrispVAE is a decoder only. Load the MiniMax-H3 VAE with 'Load VAE' to encode.")

    encode_tiled = encode


def _vae_files():
    names = []
    if folder_paths is not None:
        names = [n for n in folder_paths.get_filename_list("vae") if n.endswith(".safetensors")]
    return sorted(names, key=lambda n: ("crispvae" not in n.lower(), n)) or ["minimax_h3_crispvae_int8_convrot.safetensors"]


class MiniMaxH3CrispVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (_vae_files(),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Loads a MiniMax-H3 CrispVAE decoder (bf16 or int8). Decode only."

    def load(self, vae_name):
        if folder_paths is not None:
            path = folder_paths.get_full_path("vae", vae_name)
            if path is None:
                raise FileNotFoundError(f"{vae_name} is not in ComfyUI's models/vae folder")
        else:
            path = vae_name
        return (CrispVAEWrapper(load_crispvae(path, device="cpu", dtype=torch.bfloat16)),)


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
