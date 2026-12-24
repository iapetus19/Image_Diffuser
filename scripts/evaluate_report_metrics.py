import time
import copy
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file
from transformers import CLIPModel, CLIPProcessor

print("=" * 60)
print("1. PARAMETER COUNT & STORAGE AUDIT")
print("=" * 60)
adapters = {
    "r4": Path("adapters/r4_lr1e-4"),
    "r16": Path("adapters/r16_lr1e-4")
}

for name, path in adapters.items():
    # Pick either safetensors file or backup
    candidates = list(path.glob("*.safetensors"))
    if candidates:
        weight_file = candidates[0]
        state_dict = load_file(str(weight_file))
        total_params = sum(p.numel() for p in state_dict.values())
        size_mb = weight_file.stat().st_size / (1024 * 1024)
        print(f"[{name.upper()}] Trainable Params: {total_params:,} | Disk Size: {size_mb:.2f} MB")

print("\n" + "=" * 60)
print("2. LOSS CONVERGENCE & VARIANCE (FINAL 20% OF STEPS)")
print("=" * 60)
for name, path in adapters.items():
    csv_file = path / "loss_log.csv"
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        df["smoothed_loss"] = df["loss"].rolling(window=10, min_periods=1).mean()
        tail_steps = max(1, int(len(df) * 0.20))
        tail_slice = df["smoothed_loss"].iloc[-tail_steps:]
        mean_final = tail_slice.mean()
        std_final = tail_slice.std()
        print(f"[{name.upper()}] Final Asymptotic Loss: {mean_final:.4f} ± {std_final:.4f}")

print("\n" + "=" * 60)
print("3. LATENCY & MULTI-SEED CLIP SCORE BENCHMARK")
print("=" * 60)
device = "mps" if torch.backends.mps.is_available() else "cpu"

print("[Init] Loading CLIP evaluator (openai/clip-vit-base-patch32)...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("[Init] Loading base SD v1.5 pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None
).to(device)

# Cache clean base U-Net state dict to allow instantaneous resets between runs
base_unet_weights = {k: v.clone().cpu() for k, v in pipe.unet.state_dict().items()}

def get_submodule(model, sub_path):
    curr = model
    for part in sub_path.split("."):
        if part.isdigit():
            curr = curr[int(part)]
        else:
            curr = getattr(curr, part)
    return curr

def apply_lora_directly(pipe, adapter_dir, scale=1.0):
    candidates = list(Path(adapter_dir).glob("*.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"No safetensors found in {adapter_dir}")
    
    weights = load_file(str(candidates[0]))
    fused_count = 0
    max_shift = 0.0
    
    with torch.no_grad():
        for key in list(weights.keys()):
            if "lora_A" in key:
                b_key = key.replace("lora_A", "lora_B")
                if b_key not in weights:
                    continue
                
                # Strip prefix if present
                clean_key = key
                if clean_key.startswith("unet."):
                    clean_key = clean_key[5:]
                
                # Extract layer path: down_blocks.0...to_k
                layer_path = clean_key.split(".lora_A")[0]
                
                target_layer = get_submodule(pipe.unet, layer_path)
                A = weights[key].to(device=device, dtype=torch.float32)
                B = weights[b_key].to(device=device, dtype=torch.float32)
                
                # Delta W = B @ A * scale
                delta_w = (B @ A) * scale
                
                # Add directly into layer weight
                target_layer.weight.data += delta_w.to(dtype=target_layer.weight.dtype)
                
                shift = delta_w.abs().max().item()
                if shift > max_shift:
                    max_shift = shift
                fused_count += 1
                
    print(f"  ✓ Direct Mathematical Fusion: {fused_count} layers updated | Max weight shift: {max_shift:.6f}")
    assert fused_count > 0, "No matching LoRA layers fused!"
    assert max_shift > 0.0, "Weight shift was zero!"

def calculate_clip_score(pil_img, text_prompt):
    inputs = clip_processor(text=[text_prompt], images=[pil_img], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        img_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        txt_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        sim = (img_embeds @ txt_embeds.T).item()
        return round(float(np.clip(sim * 100.0, 0, 100)), 2)

eval_prompts = [
    "a cinematic street at night under heavy rain with reflections",
    "a detailed studio portrait of a warrior wearing metal armor",
    "a massive mechanical robot in an open landscape"
]
seeds = [42, 1337]

benchmarks = {
    "Base SD1.5": None,
    "LoRA r=4": adapters["r4"],
    "LoRA r=16": adapters["r16"]
}

summary_records = []

for model_name, adapter_path in benchmarks.items():
    print(f"\nEvaluating configuration: {model_name}...")
    
    # 1. Reset U-Net to base parameters
    pipe.unet.load_state_dict({k: v.to(device) for k, v in base_unet_weights.items()})
    
    # 2. Fuse weights directly if adapter is selected
    if adapter_path:
        apply_lora_directly(pipe, adapter_path, scale=1.0)
    
    # Warmup pass
    _ = pipe("warmup prompt", num_inference_steps=5, generator=torch.Generator(device=device).manual_seed(0))
    if device == "mps":
        torch.mps.synchronize()

    latencies = []
    clip_scores = []
    
    for prompt in eval_prompts:
        for seed in seeds:
            gen = torch.Generator(device=device).manual_seed(seed)
            t0 = time.perf_counter()
            image = pipe(prompt, num_inference_steps=25, generator=gen, height=512, width=512).images[0]
            if device == "mps":
                torch.mps.synchronize()
            latency = time.perf_counter() - t0
            latencies.append(latency)
            
            score = calculate_clip_score(image, prompt)
            clip_scores.append(score)
            print(f"  • '{prompt[:30]}...' (seed {seed}): Latency = {latency:.2f}s | CLIP = {score:.2f}")

    summary_records.append({
        "Configuration": model_name,
        "Mean Latency (s)": round(float(np.mean(latencies)), 2),
        "Latency Std (s)": round(float(np.std(latencies)), 2),
        "Mean CLIP Score": round(float(np.mean(clip_scores)), 2),
        "CLIP Std": round(float(np.std(clip_scores)), 2)
    })

res_df = pd.DataFrame(summary_records)
print("\n" + "=" * 60)
print("FINAL EMPIRICAL RESULTS")
print("=" * 60)
print(res_df.to_string(index=False))

Path("outputs").mkdir(parents=True, exist_ok=True)
res_df.to_csv("outputs/ablation_benchmark_results.csv", index=False)
print("\n[Done] Saved empirical benchmark table to outputs/ablation_benchmark_results.csv")
