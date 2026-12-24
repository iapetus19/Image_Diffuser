import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from safetensors.torch import load_file


def run_svd_audit():
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)
    configs = {
        "Rank 4 (r=4)": Path("adapters/r4_lr1e-4/pytorch_lora_weights.safetensors"),
        "Rank 16 (r=16)": Path("adapters/r16_lr1e-4/pytorch_lora_weights.safetensors"),
    }

    plt.figure(figsize=(10, 5), dpi=150)

    for label, path in configs.items():
        sd = load_file(str(path))
        eranks = []
        norm_spectra = []

        for k in sd.keys():
            if "lora_A" not in k:
                continue
            b_k = k.replace("lora_A", "lora_B")
            A = sd[k].float().cpu()
            B = sd[b_k].float().cpu()
            delta = B @ A

            s = torch.linalg.svdvals(delta)
            r = A.shape[0]
            s_top = s[:r]
            p = s_top / (s_top.sum() + 1e-12)
            entropy = -torch.sum(p * torch.log(p + 1e-12)).item()
            eranks.append(np.exp(entropy))
            norm_spectra.append((s_top / s_top[0]).numpy())

        mean_erank = np.mean(eranks)
        std_erank = np.std(eranks)
        utilization = (mean_erank / r) * 100.0
        print(
            f"[{label}] Nominal Rank: {r:2d} | Mean SVD Effective Rank: {mean_erank:.2f} ± {std_erank:.2f} "
            f"| Subspace Utilization: {utilization:.1f}%"
        )

        mean_curve = np.mean(norm_spectra, axis=0)
        x_idx = np.arange(1, len(mean_curve) + 1)
        plt.plot(x_idx, mean_curve, marker="o", linewidth=2, label=f"{label} (Eff. Rank = {mean_erank:.2f}/{r})")

    plt.title("SVD Singular Value Decay Across 128 U-Net Cross-Attention Projections", fontsize=12, fontweight="bold")
    plt.xlabel("Singular Value Index (i = 1 ... r)")
    plt.ylabel("Normalized Singular Value (σ_i / σ_1)")
    plt.xticks(range(1, 17))
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    out_path = Path("outputs/plots/svd_spectrum.png")
    plt.savefig(out_path)
    plt.close()
    print(f"✓ Saved SVD Singular Value Spectrum Plot -> {out_path}")


if __name__ == "__main__":
    run_svd_audit()
