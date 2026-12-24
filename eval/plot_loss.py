import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def parse_args():
    p = argparse.ArgumentParser(description="Plot LoRA Ablation Loss Curves")
    p.add_argument("--logs", nargs="+", required=True, help="Paths to loss_log.csv files")
    p.add_argument("--labels", nargs="+", required=True, help="Labels for legend (e.g. 'r=4 lr=1e-4')")
    p.add_argument("--output", type=str, default="outputs/metrics/ablation_loss_curves.png")
    p.add_argument("--window", type=int, default=25, help="Rolling average window for smoothing")
    return p.parse_args()

def main():
    args = parse_args()
    plt.figure(figsize=(9, 5), dpi=300)

    for csv_path, label in zip(args.logs, args.labels):
        path = Path(csv_path)
        if not path.exists():
            print(f"Warning: {path} not found. Skipping.")
            continue
        df = pd.read_csv(path)
        df["smoothed"] = df["loss"].rolling(window=args.window, min_periods=1).mean()
        
        plt.plot(df["step"], df["loss"], alpha=0.18)
        plt.plot(df["step"], df["smoothed"], label=f"{label} (smoothed)", linewidth=2)

    plt.title("Latent Diffusion LoRA Training Convergence ($r \in \{4, 16\}$)", fontsize=13, fontweight="bold")
    plt.xlabel("Gradient Steps", fontsize=11)
    plt.ylabel("Noise Prediction MSE Loss ($\mathcal{L}_2$)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    plt.tight_layout()

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file)
    print(f"✓ Convergence plot saved to {out_file}")

if __name__ == "__main__":
    main()
