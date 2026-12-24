import torch
from pathlib import Path
from safetensors.torch import load_file


def test_safetensors_checkpoints_exist_and_scale():
    r4_path = Path("adapters/r4_lr1e-4/pytorch_lora_weights.safetensors")
    r16_path = Path("adapters/r16_lr1e-4/pytorch_lora_weights.safetensors")
    assert r4_path.exists(), "Missing r=4 safetensors checkpoint"
    assert r16_path.exists(), "Missing r=16 safetensors checkpoint"

    w4 = load_file(str(r4_path))
    w16 = load_file(str(r16_path))
    assert len(w4) == 256, f"Expected 256 tensors in r=4, got {len(w4)}"
    assert len(w16) == 256, f"Expected 256 tensors in r=16, got {len(w16)}"

    params_4 = sum(p.numel() for p in w4.values())
    params_16 = sum(p.numel() for p in w16.values())
    assert params_16 / params_4 == 4.0, "Rank 16 parameter count must be exactly 4.0x Rank 4"


def test_algebraic_matrix_multiplication_shapes():
    w4 = load_file("adapters/r4_lr1e-4/pytorch_lora_weights.safetensors")
    sample_a_key = [k for k in w4.keys() if "lora_A" in k][0]
    sample_b_key = sample_a_key.replace("lora_A", "lora_B")

    A = w4[sample_a_key].float()
    B = w4[sample_b_key].float()
    assert A.shape[0] == 4, f"Expected rank 4 on lora_A dim 0, got {A.shape}"
    assert B.shape[1] == 4, f"Expected rank 4 on lora_B dim 1, got {B.shape}"

    delta_w = B @ A
    assert delta_w.shape == (B.shape[0], A.shape[1])
    assert delta_w.abs().max().item() > 0.0, "LoRA delta_w is all zeros"
