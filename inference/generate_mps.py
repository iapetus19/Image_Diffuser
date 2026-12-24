import argparse
import time
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# Standardized prompt suite for ablation evaluation
EVAL_PROMPTS = [
    ("street", "sks retro anime, a neon-lit rain-slicked city street at dusk, cinematic framing, 1980s cel shaded"),
    ("portrait", "sks retro anime, portrait of a young pilot wearing an aviator jacket and headset, vintage grain"),
    ("scenery", "sks retro anime, a quiet train station overlooking summer clouds and green hills, nostalgic"),
    ("mech", "sks retro anime, a giant vintage humanoid robot standing in a misty valley, hand drawn lineart")
]

def parse_args():
    p = argparse.ArgumentParser(description="M4 MPS Benchmark & Inference")
    p.add_argument("--adapter_path", type=str, default=None, help="Path to adapter folder or None for base SD1.5")
    p.add_argument("--output_dir", type=str, default="outputs/samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.5)
    return p.parse_args()

def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Engine] Targeting device: {device}")

    # Load base SD1.5 in float16 for Apple Silicon unified memory efficiency
    model_id = "runwayml/stable-diffusion-v1-5"
    print(f"[Model] Loading base pipeline: {model_id}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None
    )
    # Fast DPM-Solver++ scheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.to(device)

    tag = "base"
    if args.adapter_path:
        tag = Path(args.adapter_path).name
        print(f"[LoRA] Fusing adapter: {args.adapter_path}")
        pipe.load_lora_weights(args.adapter_path)

    print("\n--- Running Evaluation Benchmark ---")
    latencies = []
    
    for label, prompt in EVAL_PROMPTS:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        
        start_t = time.perf_counter()
        image = pipe(
            prompt=prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=generator
        ).images[0]
        elapsed = time.perf_counter() - start_t
        latencies.append(elapsed)

        save_name = out_dir / f"{tag}_{label}_seed{args.seed}.png"
        image.save(save_name)
        print(f"  ✓ [{label}] saved -> {save_name.name} ({elapsed:.2f}s)")

    avg_latency = sum(latencies) / len(latencies)
    print(f"\n[Bench] Complete. Average latency per 512x512 frame: {avg_latency:.2f}s on M4 MPS.")

if __name__ == "__main__":
    main()
