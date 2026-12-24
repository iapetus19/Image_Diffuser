import time
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from safetensors.torch import load_file


@dataclass
class FusionTelemetry:
    adapter_name: str
    rank: int
    fused_layers: int
    trainable_params: int
    file_size_mb: float
    fusion_time_ms: float
    max_weight_delta: float
    mean_frobenius_norm: float
    mean_effective_rank: float
    block_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    block_norms: Dict[str, List[float]] = field(default_factory=dict)
    block_eranks: Dict[str, List[float]] = field(default_factory=dict)


class AlgebraicLoRAFusionEngine:
    """
    Block-Disentangled Algebraic LoRA Fusion Engine:
        W_fused^(b) = W_0^(b) + lambda_b * (alpha / r) * (B @ A)
    Supports independent scaling of Encoder (down_blocks), Bottleneck (mid_block),
    and Decoder (up_blocks) plus SVD Shannon Effective Rank auditing.
    """

    def __init__(self, unet: torch.nn.Module, device: str = "mps"):
        self.unet = unet
        self.device = device
        self._cached_base_projections: Dict[str, torch.Tensor] = {}
        self.active_adapter: Optional[str] = None
        self.last_telemetry: Optional[FusionTelemetry] = None

    @staticmethod
    def _resolve_submodule(root_module: torch.nn.Module, layer_path: str) -> torch.nn.Module:
        curr = root_module
        for part in layer_path.split("."):
            curr = curr[int(part)] if part.isdigit() else getattr(curr, part)
        return curr

    @staticmethod
    def _resolve_safetensors_path(adapter_dir: str | Path) -> Path:
        folder = Path(adapter_dir)
        primary = folder / "pytorch_lora_weights.safetensors"
        if primary.exists():
            return primary
        candidates = list(folder.glob("*.safetensors"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(f"No .safetensors file found inside {adapter_dir}")

    @staticmethod
    def _compute_effective_rank(A: torch.Tensor, B: torch.Tensor) -> float:
        """
        Computes Shannon Effective Rank of ΔW = B @ A efficiently via QR/SVD on cpu float32.
        """
        delta = (B.cpu().float() @ A.cpu().float())
        s = torch.linalg.svdvals(delta)
        s = s[s > 1e-12]
        if len(s) == 0:
            return 0.0
        p = s / s.sum()
        entropy = -torch.sum(p * torch.log(p)).item()
        return float(np.exp(entropy))

    def restore_base_weights(self) -> float:
        t0 = time.perf_counter()
        if not self._cached_base_projections:
            self.active_adapter = None
            return 0.0

        with torch.no_grad():
            for layer_path, orig_tensor in self._cached_base_projections.items():
                layer = self._resolve_submodule(self.unet, layer_path)
                layer.weight.data.copy_(orig_tensor.to(device=self.device, dtype=layer.weight.dtype))

        if self.device == "mps":
            torch.mps.synchronize()

        self.active_adapter = None
        return (time.perf_counter() - t0) * 1000.0

    def fuse_adapter(
        self,
        adapter_dir: str | Path,
        scale: float = 1.0,
        block_scales: Optional[Tuple[float, float, float]] = None,
        alpha: Optional[float] = None,
        compute_svd: bool = False,
    ) -> FusionTelemetry:
        """
        Fuses LoRA weights into U-Net with optional block-wise disentanglement:
        block_scales = (down_scale, mid_scale, up_scale)
        """
        self.restore_base_weights()
        t0 = time.perf_counter()

        weight_file = self._resolve_safetensors_path(adapter_dir)
        state_dict = load_file(str(weight_file))
        file_size_mb = weight_file.stat().st_size / (1024 * 1024)
        total_params = sum(p.numel() for p in state_dict.values())

        down_s, mid_s, up_s = block_scales if block_scales is not None else (scale, scale, scale)

        fused_count = 0
        detected_rank = 0
        max_delta = 0.0
        frob_norms: List[float] = []
        eranks: List[float] = []
        block_norms: Dict[str, List[float]] = {"down_blocks": [], "mid_block": [], "up_blocks": []}
        block_eranks: Dict[str, List[float]] = {"down_blocks": [], "mid_block": [], "up_blocks": []}

        with torch.no_grad():
            for key in state_dict.keys():
                if "lora_A" not in key:
                    continue
                b_key = key.replace("lora_A", "lora_B")
                if b_key not in state_dict:
                    continue

                clean_key = key[5:] if key.startswith("unet.") else key
                layer_path = clean_key.split(".lora_A")[0]

                target_layer = self._resolve_submodule(self.unet, layer_path)
                if layer_path not in self._cached_base_projections:
                    self._cached_base_projections[layer_path] = target_layer.weight.data.detach().cpu().clone()

                # Determine block-specific scale factor
                if layer_path.startswith("down_blocks"):
                    blk_name, local_scale = "down_blocks", down_s
                elif layer_path.startswith("mid_block"):
                    blk_name, local_scale = "mid_block", mid_s
                else:
                    blk_name, local_scale = "up_blocks", up_s

                A = state_dict[key].to(device=self.device, dtype=torch.float32)
                B = state_dict[b_key].to(device=self.device, dtype=torch.float32)

                r = A.shape[0]
                detected_rank = r
                eff_alpha = float(alpha) if alpha is not None else float(r)
                multiplier = local_scale * (eff_alpha / float(r))

                delta_w = (B @ A) * multiplier
                target_layer.weight.data.add_(delta_w.to(dtype=target_layer.weight.dtype))

                layer_max = delta_w.abs().max().item()
                layer_frob = torch.linalg.norm(delta_w, ord="fro").item()
                max_delta = max(max_delta, layer_max)
                frob_norms.append(layer_frob)
                block_norms[blk_name].append(layer_frob)

                if compute_svd:
                    er = self._compute_effective_rank(A, B)
                    eranks.append(er)
                    block_eranks[blk_name].append(er)

                fused_count += 1

        if self.device == "mps":
            torch.mps.synchronize()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if fused_count == 0:
            raise RuntimeError(f"No LoRA layers fused from {adapter_dir}")

        telemetry = FusionTelemetry(
            adapter_name=Path(adapter_dir).name,
            rank=detected_rank,
            fused_layers=fused_count,
            trainable_params=total_params,
            file_size_mb=round(file_size_mb, 2),
            fusion_time_ms=round(elapsed_ms, 2),
            max_weight_delta=round(max_delta, 6),
            mean_frobenius_norm=round(sum(frob_norms) / len(frob_norms), 4),
            mean_effective_rank=round(sum(eranks) / len(eranks), 2) if eranks else float(detected_rank),
            block_scales=(round(down_s, 2), round(mid_s, 2), round(up_s, 2)),
            block_norms=block_norms,
            block_eranks=block_eranks,
        )
        self.active_adapter = str(adapter_dir)
        self.last_telemetry = telemetry
        return telemetry
