import torch
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Dict
from transformers import CLIPModel, CLIPProcessor


class MultimodalEvaluator:
    """Computes CLIP alignment, pixel-space latent trajectory divergence, and residual heatmaps."""

    def __init__(self, device: str = "mps", clip_id: str = "openai/clip-vit-base-patch32"):
        self.device = device
        self.clip_model = CLIPModel.from_pretrained(clip_id).to(device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_id)

    def clip_score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.clip_processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            img_e = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            txt_e = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            sim = (img_e @ txt_e.T).item()
            return round(float(np.clip(sim * 100.0, 0.0, 100.0)), 2)

    @staticmethod
    def pixel_divergence_rmse(img_a: Image.Image, img_b: Image.Image) -> float:
        """Computes Root Mean Squared Error (0-255 scale) between two identically seeded generations."""
        arr_a = np.asarray(img_a, dtype=np.float32)
        arr_b = np.asarray(img_b, dtype=np.float32)
        return round(float(np.sqrt(np.mean((arr_a - arr_b) ** 2))), 2)

    @staticmethod
    def create_residual_heatmap(base_img: Image.Image, adapted_img: Image.Image) -> Image.Image:
        """Generates a colorized magma-style residual heatmap showing spatial LoRA intervention."""
        arr_base = np.asarray(base_img, dtype=np.float32)
        arr_adapt = np.asarray(adapted_img, dtype=np.float32)
        diff = np.mean(np.abs(arr_adapt - arr_base), axis=-1)
        norm_diff = np.clip(diff / 90.0, 0.0, 1.0)

        r = np.clip(norm_diff * 3.0, 0.0, 1.0) * 255.0
        g = np.clip(norm_diff * 3.0 - 1.0, 0.0, 1.0) * 255.0
        b = np.clip(norm_diff * 3.0 - 2.0, 0.0, 1.0) * 255.0
        heatmap_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return Image.fromarray(heatmap_rgb)


def analyze_loss_csv(csv_path: str | Path, tail_fraction: float = 0.20) -> Dict[str, float]:
    path = Path(csv_path)
    if not path.exists():
        return {"mean_tail_loss": 0.0, "std_tail_loss": 0.0, "min_loss": 0.0}
    df = pd.read_csv(path)
    smoothed = df["loss"].rolling(window=10, min_periods=1).mean()
    tail_n = max(1, int(len(smoothed) * tail_fraction))
    tail = smoothed.iloc[-tail_n:]
    return {
        "mean_tail_loss": round(float(tail.mean()), 4),
        "std_tail_loss": round(float(tail.std()), 4),
        "min_loss": round(float(smoothed.min()), 4),
    }
