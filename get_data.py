# filepath: get_data.py
import os
from datasets import load_dataset

os.makedirs("data/raw", exist_ok=True)
print("Downloading Retro Anime / Hand-Drawn film stills...")

# 810 curated hand-drawn anime stills with vintage cel-shading and palettes
ds = load_dataset("Nechintosh/ghibli", split="train")

count = 0
for idx, item in enumerate(ds):
    img = item["image"].convert("RGB")
    img.save(f"data/raw/retro_{count:03d}.png")
    count += 1
    if count >= 40:  # 40 images is the sweet spot for SD1.5 LoRA
        break

print(f"Done! {count} authentic retro anime stills saved to data/raw/")
