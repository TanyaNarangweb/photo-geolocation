"""Loads a frozen CLIP image encoder and turns images into L2-normalised embeddings."""
import torch
from transformers import CLIPModel, CLIPImageProcessor

DEFAULT_MODEL = "openai/clip-vit-large-patch14"


def load_clip(model_name=DEFAULT_MODEL, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    # Load then cast: avoids the torch_dtype/dtype argument rename between transformers versions.
    model = CLIPModel.from_pretrained(model_name).to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)          # the encoder stays frozen
    processor = CLIPImageProcessor.from_pretrained(model_name)
    return model, processor, device


@torch.no_grad()
def embed_pixels(model, pixel_values, device):
    """pixel_values: (B, 3, H, W) from CLIPImageProcessor. Returns (B, D) float32, unit norm.

    Calls the vision tower + projection directly, which behaves the same across
    transformers versions (get_image_features changed its return type in newer releases).
    """
    dtype = next(model.parameters()).dtype
    vision_out = model.vision_model(pixel_values=pixel_values.to(device, dtype))
    emb = model.visual_projection(vision_out.pooler_output).float()
    return torch.nn.functional.normalize(emb, dim=-1)
