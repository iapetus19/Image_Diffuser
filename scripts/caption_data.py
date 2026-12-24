import os
import json
import random
from pathlib import Path
from PIL import Image, ImageOps
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/processed/train")
VAL_DIR = Path("data/processed/val")
TRIGGER = "sks retro anime"

print("[1/5] Initializing directories...")
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

files = sorted([f for f in RAW_DIR.glob("*") if f.suffix.lower() in {".png", ".jpg", ".jpeg"}])
if not files:
    raise SystemExit("Error: No images found in data/raw/")
print(f"[2/5] Discovered {len(files)} source images.")

# 90% train, 10% val split
random.seed(42)
random.shuffle(files)
val_count = max(1, int(len(files) * 0.1))
val_files = files[:val_count]
train_files = files[val_count:]

print("[3/5] Loading BLIP captioning model (forcing CPU for stability)...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base", 
    torch_dtype=torch.float32
).to("cpu")
model.eval()

def process_image_split(file_list, target_dir, split_name):
    print(f"[4/5] Processing {split_name} split ({len(file_list)} images)...")
    records = []
    
    for idx, path in enumerate(file_list):
        # Open, standardize EXIF orientation, and crop/resize to 512x512
        img = Image.open(path).convert("RGB")
        img = ImageOps.fit(img, (512, 512), method=Image.Resampling.LANCZOS)
        
        filename = f"{idx:04d}.png"
        save_path = target_dir / filename
        img.save(save_path, format="PNG")
        
        # Generate caption with greedy decoding
        inputs = processor(images=img, return_tensors="pt")
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=35, num_beams=1)
        
        caption = processor.decode(output_ids[0], skip_special_tokens=True).strip().rstrip(".")
        full_text = f"{TRIGGER}, {caption}"
        
        records.append({"file_name": filename, "text": full_text})
        print(f"  [{split_name} {idx+1}/{len(file_list)}] -> {filename}: '{full_text}'")
        
    metadata_path = target_dir / "metadata.jsonl"
    with open(metadata_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved metadata: {metadata_path}")

process_image_split(train_files, TRAIN_DIR, "train")
process_image_split(val_files, VAL_DIR, "val")

print("\n[5/5] Data preprocessing complete!")
