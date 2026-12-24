from pathlib import Path
import gradio as gr
from lora_ablation.core.engine import MPSDiffusionEngine
from lora_ablation.eval.metrics import MultimodalEvaluator

engine = MPSDiffusionEngine()
evaluator = MultimodalEvaluator(device=engine.device)

PRESETS = {
    "Coastal Motorcycle (Seed 77)": (
        "medium-wide shot, Studio Ghibli anime film frame, a sleek metallic blue sport motorcycle parked on a winding mountain cliff road at golden hour, rider in a jacket looking out at a sea of glowing sunset clouds and green valleys below, crisp cel shading, Hayao Miyazaki art",
        "photorealistic, 3d render, CGI, photography, extra wheels, deformed bike, cropped, close-up, blurry, low quality, watermark",
        0.25, 0.40, 1.10, 77,
    ),
    "Floating Clockwork Airship": (
        "wide cinematic angle, Studio Ghibli anime fantasy, a vintage brass steampunk airship with white canvas wings docked at a mossy stone clocktower floating in the sky, fluttering signal flags, towering white cumulonimbus clouds, bright blue sky, warm sunlight, detailed cel shaded background art",
        "photorealistic, 3d render, CGI, modern airplane, dark, gritty, blurry, low resolution, deformed structure, watermark",
        0.35, 0.50, 1.05, 1024,
    ),
    "Armored Cat Knight": (
        "Studio Ghibli style, anime film screenshot, an adorable fluffy ginger kitten knight wearing a shiny silver medieval breastplate and flowing white cape, holding a medieval broadsword with both paws, standing in a lush windswept green grass meadow under dramatic hand-painted clouds, warm golden sunset rim lighting, cel shaded, Hayao Miyazaki aesthetic",
        "photorealistic, 3d render, CGI, photography, helmet, visor, human face, tall human body, cropped head, multiple cats, blurry, low quality, deformed",
        0.30, 0.45, 1.05, 42,
    ),
    "Torii Forest Shrine": (
        "medium-wide shot, Studio Ghibli anime scene, a lone wandering swordsman in a straw hat standing on ancient moss-covered stone stairs beneath a weathered red wooden torii gate, giant cedar forest, golden sunbeams piercing through morning mist, lush green ferns, gouache anime painting",
        "close-up face, cropped head, photorealistic, 3d render, CGI, pitch black, blurry, deformed limbs, bad anatomy, watermark",
        0.30, 0.45, 1.15, 888,
    ),
}

CUSTOM_CSS = """
.gradio-container { max-width: 1380px !important; margin: auto !important; font-family: 'Inter', -apple-system, sans-serif; }
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #090d16 100%);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}
.hero-title { font-size: 26px; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; margin-bottom: 6px; }
.hero-sub { font-size: 14.5px; color: #cbd5e1; line-height: 1.5; margin-bottom: 16px; }
.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 10px; }
.kpi-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 12px 14px;
}
.kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
.kpi-val { font-size: 18px; font-weight: 700; color: #38bdf8; margin-top: 2px; }
.kpi-sub { font-size: 11.5px; color: #64748b; }
"""

HERO_HTML = f"""
<div class="hero-box">
  <div class="hero-title">⚡ Stable Diffusion v1.5 — Block-Disentangled LoRA & Spectral Ablation Engine</div>
  <div class="hero-sub">
    Production inference workbench featuring <b>In-Place Algebraic Weight Fusion</b>
    (<code>W_fused^(b) = W_0^(b) + λ_b(α/r)BA</code>), <b>U-Net Structure/Style Routing</b>,
    and <b>SVD Shannon Effective Rank Auditing</b> on <code>{engine.device.upper()}</code>.
  </div>
  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-label">Parameter Compression</div>
      <div class="kpi-val">3.08 MB vs 12.20 MB</div>
      <div class="kpi-sub">r=4 (797K) vs r=16 (3.18M params)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">SVD Effective Rank</div>
      <div class="kpi-val">3.50/4 vs 11.87/16</div>
      <div class="kpi-sub">87.6% vs 74.2% subspace utilization</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Spectral Weight Norm</div>
      <div class="kpi-val">0.9994 vs 0.5244</div>
      <div class="kpi-sub">Mean Frobenius ||ΔW||_F across 128 layers</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Inference Overhead</div>
      <div class="kpi-val">0.0s (O(1) Fused)</div>
      <div class="kpi-sub">~335ms zero-drift hot-swap</div>
    </div>
  </div>
</div>
"""


def apply_preset(preset_name):
    p, n, d, m, u, s = PRESETS[preset_name]
    return p, n, d, m, u, s


def run_ablation_arena(prompt, neg_prompt, down_s, mid_s, up_s, scheduler, freeu, steps, cfg, seed):
    blocks = (down_s, mid_s, up_s)
    base_res = engine.generate(
        prompt, neg_prompt, "base", block_scales=(0, 0, 0),
        scheduler_name=scheduler, enable_freeu=freeu, steps=steps, guidance_scale=cfg, seed=seed
    )
    r4_res = engine.generate(
        prompt, neg_prompt, "r4", block_scales=blocks,
        scheduler_name=scheduler, enable_freeu=freeu, steps=steps, guidance_scale=cfg, seed=seed
    )
    r16_res = engine.generate(
        prompt, neg_prompt, "r16", block_scales=blocks,
        scheduler_name=scheduler, enable_freeu=freeu, steps=steps, guidance_scale=cfg, seed=seed
    )

    c_base = evaluator.clip_score(base_res.image, prompt)
    c_r4 = evaluator.clip_score(r4_res.image, prompt)
    c_r16 = evaluator.clip_score(r16_res.image, prompt)

    rmse_r4 = evaluator.pixel_divergence_rmse(base_res.image, r4_res.image)
    rmse_r16 = evaluator.pixel_divergence_rmse(base_res.image, r16_res.image)

    hm_r4 = evaluator.create_residual_heatmap(base_res.image, r4_res.image)
    hm_r16 = evaluator.create_residual_heatmap(base_res.image, r16_res.image)

    summary_md = f"""
| Telemetry Metric | Base SD 1.5 (Unadapted) | LoRA Rank 4 (3.08 MB) | LoRA Rank 16 (12.20 MB) |
| :--- | :---: | :---: | :---: |
| **Block Routing (`λ_down, λ_mid, λ_up`)** | `(0.0, 0.0, 0.0)` | `{blocks}` | `{blocks}` |
| **SVD Effective Rank (`erank`)** | `0.00` | `3.50 / 4 (87.6%)` | `11.87 / 16 (74.2%)` |
| **CLIP Semantic Alignment** | `{c_base}` | `{c_r4}` | `{c_r16}` |
| **Pixel Trajectory RMSE vs Base** | `0.00 (Ref)` | `{rmse_r4}` | `{rmse_r16}` |
| **Mean Frobenius Norm `||ΔW||_F`** | `0.0000` | `{r4_res.fusion_telemetry.mean_frobenius_norm}` | `{r16_res.fusion_telemetry.mean_frobenius_norm}` |
| **Hot-Swap Fusion Latency** | `0.00 ms` | `{r4_res.fusion_telemetry.fusion_time_ms} ms` | `{r16_res.fusion_telemetry.fusion_time_ms} ms` |
| **Denoising Latency ({steps} steps)** | `{base_res.latency_sec}s` | `{r4_res.latency_sec}s` | `{r16_res.latency_sec}s` |
"""
    return base_res.image, r4_res.image, r16_res.image, hm_r4, hm_r16, summary_md


def run_single_studio(prompt, neg_prompt, adapter_id, down_s, mid_s, up_s, scheduler, freeu, steps, cfg, seed):
    res = engine.generate(
        prompt=prompt,
        negative_prompt=neg_prompt,
        adapter_id=adapter_id,
        block_scales=(down_s, mid_s, up_s),
        scheduler_name=scheduler,
        enable_freeu=freeu,
        steps=steps,
        guidance_scale=cfg,
        seed=seed,
    )
    c_score = evaluator.clip_score(res.image, prompt)
    if res.fusion_telemetry:
        t = res.fusion_telemetry
        telemetry_md = (
            f"### Live Synthesis Telemetry\n"
            f"- **Active Adapter:** `{adapter_id.upper()}` (Nominal Rank `{t.rank}`, `{t.file_size_mb} MB`) | **FreeU Fourier Modulation:** `{res.freeu_enabled}`\n"
            f"- **Block Routing (`Down / Mid / Up`):** `{t.block_scales}` | **Hot-Swap Fusion:** `{t.fusion_time_ms} ms` across `{t.fused_layers}` projections\n"
            f"- **Spectral Norm `||ΔW||_F`:** `{t.mean_frobenius_norm}` | **Max Weight Shift `|ΔW|`:** `{t.max_weight_delta}`\n"
            f"- **Latency:** `{res.latency_sec}s` (`{scheduler}`, `{steps}` steps) | **CLIP Score:** `{c_score}` | **Memory:** `{res.memory_allocated_mb} MB`"
        )
    else:
        telemetry_md = (
            f"### Live Synthesis Telemetry\n"
            f"- **Active Adapter:** `BASE SD 1.5 (Unadapted)` | **FreeU Fourier Modulation:** `{res.freeu_enabled}`\n"
            f"- **Latency:** `{res.latency_sec}s` (`{scheduler}`, `{steps}` steps) | **CLIP Score:** `{c_score}` | **Memory:** `{res.memory_allocated_mb} MB`"
        )
    return res.image, telemetry_md


def load_existing_plot(path_str: str):
    p = Path(path_str)
    return str(p) if p.exists() else None


with gr.Blocks(title="SD 1.5 LoRA Ablation & Spectral Workbench", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML(HERO_HTML)

    with gr.Tabs():
        # TAB 1: HERO 3-WAY ABLATION ARENA
        with gr.TabItem("⚡ 1. 3-Way Rank Ablation Arena (Base vs r=4 vs r=16)"):
            with gr.Row():
                a_preset = gr.Dropdown(
                    choices=list(PRESETS.keys()),
                    value="Coastal Motorcycle (Seed 77)",
                    label="✨ Curated Showcase Presets (Auto-Configures Prompt, Seed & Block Routing)",
                    scale=2,
                )
                a_sched = gr.Dropdown(choices=["dpm++_karras", "pndm"], value="dpm++_karras", label="ODE Solver", scale=1)
                a_freeu = gr.Checkbox(value=True, label="Enable FreeU Fourier Modulation", scale=1)

            with gr.Row():
                a_prompt = gr.Textbox(
                    label="Conditioning Prompt",
                    value=PRESETS["Coastal Motorcycle (Seed 77)"][0],
                    lines=2,
                    scale=3,
                )
                a_neg = gr.Textbox(
                    label="Negative Prompt",
                    value=PRESETS["Coastal Motorcycle (Seed 77)"][1],
                    lines=2,
                    scale=2,
                )

            with gr.Row():
                a_down = gr.Slider(0.0, 1.5, value=0.25, step=0.05, label="Encoder λ_down (Macro Layout)")
                a_mid = gr.Slider(0.0, 1.5, value=0.40, step=0.05, label="Bottleneck λ_mid (Subject Pose)")
                a_up = gr.Slider(0.0, 1.5, value=1.10, step=0.05, label="Decoder λ_up (Ghibli Brushwork)")
                a_steps = gr.Slider(15, 35, value=22, step=1, label="Steps")
                a_cfg = gr.Slider(1.0, 14.0, value=7.5, step=0.5, label="CFG")
                a_seed = gr.Number(value=77, label="Seed", precision=0)

            a_btn = gr.Button("🚀 Execute 3-Way Block-Disentangled Ablation (Base vs r=4 vs r=16)", variant="primary", size="lg")

            a_table = gr.Markdown("*Select a preset or click **Execute 3-Way Block-Disentangled Ablation** to compute live comparative telemetry.*")

            with gr.Row():
                img_base = gr.Image(label="Base SD 1.5 (Unadapted Reference)", type="pil")
                img_r4 = gr.Image(label="LoRA Rank 4 (3.08 MB | erank=3.50)", type="pil")
                img_r16 = gr.Image(label="LoRA Rank 16 (12.20 MB | erank=11.87)", type="pil")

            with gr.Row():
                hm_4 = gr.Image(label="Spatial Residual Heatmap |r=4 - Base|", type="pil")
                hm_16 = gr.Image(label="Spatial Residual Heatmap |r=16 - Base|", type="pil")

            a_preset.change(
                apply_preset,
                inputs=[a_preset],
                outputs=[a_prompt, a_neg, a_down, a_mid, a_up, a_seed],
            )
            a_btn.click(
                run_ablation_arena,
                inputs=[a_prompt, a_neg, a_down, a_mid, a_up, a_sched, a_freeu, a_steps, a_cfg, a_seed],
                outputs=[img_base, img_r4, img_r16, hm_4, hm_16, a_table],
            )

        # TAB 2: SINGLE-FRAME INTERACTIVE STUDIO
        with gr.TabItem("🎨 2. Interactive Block-Routing & FreeU Studio"):
            with gr.Row():
                with gr.Column(scale=1):
                    s_preset = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value="Coastal Motorcycle (Seed 77)",
                        label="✨ Load Scene Preset",
                    )
                    s_prompt = gr.Textbox(
                        label="Prompt",
                        value=PRESETS["Coastal Motorcycle (Seed 77)"][0],
                        lines=3,
                    )
                    s_neg = gr.Textbox(
                        label="Negative Prompt",
                        value=PRESETS["Coastal Motorcycle (Seed 77)"][1],
                        lines=2,
                    )
                    with gr.Row():
                        s_adapter = gr.Dropdown(choices=["base", "r4", "r16"], value="r16", label="Active Adapter")
                        s_sched = gr.Dropdown(choices=["dpm++_karras", "pndm"], value="dpm++_karras", label="ODE Solver")
                        s_freeu = gr.Checkbox(value=True, label="FreeU Fourier Boost")

                    gr.Markdown("#### U-Net Topological Scale Routing (`λ_down`, `λ_mid`, `λ_up`)")
                    with gr.Row():
                        s_down = gr.Slider(0.0, 1.5, value=0.25, step=0.05, label="λ_down (Encoder)")
                        s_mid = gr.Slider(0.0, 1.5, value=0.40, step=0.05, label="λ_mid (Bottleneck)")
                        s_up = gr.Slider(0.0, 1.5, value=1.10, step=0.05, label="λ_up (Decoder)")

                    with gr.Row():
                        s_steps = gr.Slider(15, 40, value=22, step=1, label="Inference Steps")
                        s_cfg = gr.Slider(1.0, 14.0, value=7.5, step=0.5, label="CFG Scale")
                        s_seed = gr.Number(value=77, label="Seed", precision=0)

                    s_btn = gr.Button("⚡ Synthesize Frame", variant="primary", size="lg")

                with gr.Column(scale=1):
                    s_out = gr.Image(label="Synthesized Frame (512x512)", type="pil")
                    s_telemetry = gr.Markdown("Ready for synthesis.")

            s_preset.change(
                apply_preset,
                inputs=[s_preset],
                outputs=[s_prompt, s_neg, s_down, s_mid, s_up, s_seed],
            )
            s_btn.click(
                run_single_studio,
                inputs=[s_prompt, s_neg, s_adapter, s_down, s_mid, s_up, s_sched, s_freeu, s_steps, s_cfg, s_seed],
                outputs=[s_out, s_telemetry],
            )

        # TAB 3: EMBEDDED SVD & EMPIRICAL BENCHMARK DASHBOARD
        with gr.TabItem("📊 3. Spectral SVD & Empirical Telemetry Gallery"):
            gr.Markdown(
                "### Verified Offline Benchmark Artifacts\n"
                "Pre-computed across 128 U-Net Cross-Attention layers (`to_q`, `to_k`, `to_v`, `to_out.0`) on Apple Silicon M4 MPS."
            )
            with gr.Row():
                gr.Image(value=load_existing_plot("outputs/plots/svd_spectrum.png"), label="SVD Singular Value Decay & Effective Rank (3.50/4 vs 11.87/16)")
                gr.Image(value=load_existing_plot("outputs/plots/layer_norms.png"), label="Topological Frobenius Norm ||ΔW||_F (Encoder vs Bottleneck vs Decoder)")
            with gr.Row():
                gr.Image(value=load_existing_plot("outputs/plots/loss_convergence.png"), label="Smoothed Training MSE Loss Convergence")
                gr.Image(value=load_existing_plot("outputs/grids/ablation_master_grid.png"), label="5-Column Master Ablation & Residual Heatmap Grid")

if __name__ == "__main__":
    demo.launch(inbrowser=True)
