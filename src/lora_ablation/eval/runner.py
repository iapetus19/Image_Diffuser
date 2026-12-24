import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image, ImageDraw
from lora_ablation.core.engine import MPSDiffusionEngine
from lora_ablation.eval.metrics import MultimodalEvaluator, analyze_loss_csv


BENCHMARK_PROMPTS = [
    ("street", "a cyberpunk city street at night under heavy rain with neon reflections, cinematic lighting"),
    ("warrior", "a fierce portrait of an armored medieval knight holding a broadsword, moody storm sky"),
    ("scenery", "an ancient overgrown temple ruin in a misty mountain valley at golden hour, photorealistic"),
    ("mech", "a massive industrial autonomous mech robot standing in a desert canyon, detailed metal"),
]
SEEDS = [42]


def plot_diagnostics(r4_tel, r16_tel):
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)

    # 1. Smoothed Loss Convergence Plot
    plt.figure(figsize=(10, 5), dpi=150)
    for label, path, color in [
        ("Rank 4 (r=4, 3.08 MB)", Path("adapters/r4_lr1e-4/loss_log.csv"), "#2563eb"),
        ("Rank 16 (r=16, 12.10 MB)", Path("adapters/r16_lr1e-4/loss_log.csv"), "#ea580c"),
    ]:
        if path.exists():
            df = pd.read_csv(path)
            smooth = df["loss"].rolling(window=12, min_periods=1).mean()
            std = df["loss"].rolling(window=12, min_periods=1).std().fillna(0)
            plt.plot(df["step"], smooth, label=label, color=color, linewidth=2)
            plt.fill_between(df["step"], smooth - std, smooth + std, color=color, alpha=0.15)

    plt.title("LoRA Rank Ablation: Smoothed MSE Loss Convergence & Variance Bands", fontsize=12, fontweight="bold")
    plt.xlabel("Training Step")
    plt.ylabel("MSE Noise Prediction Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("outputs/plots/loss_convergence.png")
    plt.close()

    # 2. Layer-Wise Frobenius Norm Distribution
    plt.figure(figsize=(9, 5), dpi=150)
    blocks = ["down_blocks", "mid_block", "up_blocks"]
    x = np.arange(len(blocks))
    width = 0.35

    r4_means = [np.mean(r4_tel.block_norms[b]) if r4_tel.block_norms[b] else 0 for b in blocks]
    r16_means = [np.mean(r16_tel.block_norms[b]) if r16_tel.block_norms[b] else 0 for b in blocks]

    plt.bar(x - width / 2, r4_means, width, label="Rank 4 (r=4)", color="#3b82f6")
    plt.bar(x + width / 2, r16_means, width, label="Rank 16 (r=16)", color="#f97316")
    plt.xticks(x, ["Encoder (down_blocks)", "Bottleneck (mid_block)", "Decoder (up_blocks)"])
    plt.ylabel("Mean Frobenius Norm ||ΔW||_F")
    plt.title("Spectral Magnitude of LoRA Weight Updates Across U-Net Topology", fontsize=12, fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("outputs/plots/layer_norms.png")
    plt.close()
    print("  ✓ [Plots] Saved outputs/plots/loss_convergence.png & outputs/plots/layer_norms.png")


def build_master_grid(saved_images, evaluator):
    """Creates a 5-column visual ablation grid: Base | r=4 | r=16 | Δ(r=4) Heatmap | Δ(r=16) Heatmap."""
    Path("outputs/grids").mkdir(parents=True, exist_ok=True)
    cell = 384
    header_h = 48
    label_w = 110
    cols = ["Base SD 1.5", "LoRA r=4 (3MB)", "LoRA r=16 (12MB)", "Δ |r=4 - Base|", "Δ |r=16 - Base|"]

    width = label_w + cell * len(cols)
    height = header_h + cell * len(BENCHMARK_PROMPTS)
    grid = Image.new("RGB", (width, height), color=(18, 18, 22))
    draw = ImageDraw.Draw(grid)

    for c_idx, title in enumerate(cols):
        x = label_w + c_idx * cell + 20
        draw.text((x, 16), title, fill=(240, 240, 245))

    for r_idx, (tag, _) in enumerate(BENCHMARK_PROMPTS):
        y = header_h + r_idx * cell
        draw.text((16, y + cell // 2 - 8), tag.upper(), fill=(200, 200, 210))

        base_img = saved_images[("base", tag, 42)]
        r4_img = saved_images[("r4", tag, 42)]
        r16_img = saved_images[("r16", tag, 42)]
        hm_r4 = evaluator.create_residual_heatmap(base_img, r4_img)
        hm_r16 = evaluator.create_residual_heatmap(base_img, r16_img)

        for c_idx, im in enumerate([base_img, r4_img, r16_img, hm_r4, hm_r16]):
            grid.paste(im.resize((cell, cell)), (label_w + c_idx * cell, y))

    out_file = Path("outputs/grids/ablation_master_grid.png")
    grid.save(out_file)
    print(f"  ✓ [Grid] Saved 5-column master ablation & residual heatmap grid -> {out_file}")


def run_full_benchmark():
    Path("outputs/samples").mkdir(parents=True, exist_ok=True)
    engine = MPSDiffusionEngine()
    evaluator = MultimodalEvaluator(device=engine.device)

    # Pre-audit both adapters & generate diagnostic plots immediately (takes <50ms)
    print("\n[Phase 1] Auditing LoRA Spectral Norms & Generating Plots...")
    tel_r4 = engine.switch_adapter("r4", lora_scale=1.0)
    tel_r16 = engine.switch_adapter("r16", lora_scale=1.0)
    plot_diagnostics(tel_r4, tel_r16)

    engine.switch_adapter("base")
    engine.warmup()

    saved_images = {}
    records = []
    telemetries = {"r4": tel_r4, "r16": tel_r16}

    for adapter_id in ["base", "r4", "r16"]:
        print(f"\n{'='*65}\n[Benchmarking Configuration]: {adapter_id.upper()}\n{'='*65}")
        tel = engine.switch_adapter(adapter_id, lora_scale=1.0)
        if tel:
            print(
                f"  ✓ Fused {tel.fused_layers} layers in {tel.fusion_time_ms}ms | "
                f"Params: {tel.trainable_params:,} | Max |ΔW|: {tel.max_weight_delta} | "
                f"Mean ||ΔW||_F: {tel.mean_frobenius_norm}"
            )

        latencies, clip_scores, rmse_shifts = [], [], []

        for tag, prompt in BENCHMARK_PROMPTS:
            for seed in SEEDS:
                res = engine.generate(prompt=prompt, adapter_id=adapter_id, seed=seed, steps=25)
                saved_images[(adapter_id, tag, seed)] = res.image
                res.image.save(f"outputs/samples/{adapter_id}_{tag}_seed{seed}.png")

                c_score = evaluator.clip_score(res.image, prompt)
                base_ref = saved_images[("base", tag, seed)]
                rmse = 0.0 if adapter_id == "base" else evaluator.pixel_divergence_rmse(base_ref, res.image)

                latencies.append(res.latency_sec)
                clip_scores.append(c_score)
                rmse_shifts.append(rmse)
                print(
                    f"  • [{tag:7s} | seed={seed}] Latency={res.latency_sec:.2f}s | "
                    f"CLIP={c_score:.2f} | Pixel RMSE vs Base={rmse:.2f}"
                )

        loss_stats = (
            {"mean_tail_loss": 0.0, "std_tail_loss": 0.0}
            if adapter_id == "base"
            else analyze_loss_csv(f"adapters/{adapter_id}_lr1e-4/loss_log.csv")
        )

        records.append({
            "Configuration": adapter_id.upper(),
            "Rank": 0 if adapter_id == "base" else tel.rank,
            "Trainable Params": 0 if adapter_id == "base" else tel.trainable_params,
            "Size (MB)": 3430.0 if adapter_id == "base" else tel.file_size_mb,
            "Fusion Time (ms)": 0.0 if adapter_id == "base" else tel.fusion_time_ms,
            "Mean ||ΔW||_F": 0.0 if adapter_id == "base" else tel.mean_frobenius_norm,
            "Tail Loss": f"{loss_stats['mean_tail_loss']:.4f} ± {loss_stats['std_tail_loss']:.4f}" if adapter_id != "base" else "N/A",
            "Latency (s)": f"{np.mean(latencies):.2f} ± {np.std(latencies):.2f}",
            "CLIP Score": f"{np.mean(clip_scores):.2f} ± {np.std(clip_scores):.2f}",
            "Pixel RMSE vs Base": round(float(np.mean(rmse_shifts)), 2),
        })

    df = pd.DataFrame(records)
    print(f"\n{'='*80}\nFINAL VERIFIED ABLATION TABLE\n{'='*80}")
    print(df.to_string(index=False))

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/reports/benchmark_metrics.csv", index=False)
    build_master_grid(saved_images, evaluator)


if __name__ == "__main__":
    run_full_benchmark()
