from pathlib import Path

server_code = """import io
import time
import base64
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from lora_ablation.core.engine import MPSDiffusionEngine
from lora_ablation.eval.metrics import MultimodalEvaluator

engine: MPSDiffusionEngine | None = None
evaluator: MultimodalEvaluator | None = None

PRESETS = {
    "coastal_moto": {
        "title": "Coastal Motorcycle",
        "prompt": "medium-wide shot, Studio Ghibli anime film frame, a sleek metallic blue sport motorcycle parked on a winding mountain cliff road at golden hour, rider in a jacket looking out at a sea of glowing sunset clouds and green valleys below, crisp cel shading, Hayao Miyazaki art",
        "negative_prompt": "photorealistic, 3d render, CGI, photography, extra wheels, deformed bike, cropped, close-up, blurry, low quality, watermark",
        "down": 0.25, "mid": 0.40, "up": 1.10, "seed": 77
    },
    "portrait_ghibli": {
        "title": "Ghibli Portrait (Img2Img)",
        "prompt": "Studio Ghibli anime character portrait, close-up head and shoulders of a young man with wavy dark middle-parted hair and a neat beard, wearing a crisp white collared shirt, warm expressive anime eyes, soft sunlight, vibrant blue sky with fluffy white Ghibli clouds in background, cel shaded, Hayao Miyazaki art",
        "negative_prompt": "photorealistic, 3d render, CGI, photography, deformed face, asymmetric eyes, blurry, low quality, watermark",
        "down": 0.20, "mid": 0.35, "up": 1.15, "seed": 42
    },
    "sky_airship": {
        "title": "Clockwork Airship",
        "prompt": "wide cinematic angle, Studio Ghibli anime fantasy, a vintage brass steampunk airship with white canvas wings docked at a mossy stone clocktower floating in the sky, fluttering signal flags, towering white cumulonimbus clouds, bright blue sky, warm sunlight, detailed cel shaded background art",
        "negative_prompt": "photorealistic, 3d render, CGI, modern airplane, dark, gritty, blurry, low resolution, deformed structure, watermark",
        "down": 0.35, "mid": 0.50, "up": 1.05, "seed": 1024
    },
    "torii_shrine": {
        "title": "Torii Forest Shrine",
        "prompt": "medium-wide shot, Studio Ghibli anime scene, a lone wandering swordsman in a straw hat standing on ancient moss-covered stone stairs beneath a weathered red wooden torii gate, giant cedar forest, golden sunbeams piercing through morning mist, lush green ferns, gouache anime painting",
        "negative_prompt": "close-up face, cropped head, photorealistic, 3d render, CGI, pitch black, blurry, deformed limbs, bad anatomy, watermark",
        "down": 0.30, "mid": 0.45, "up": 1.15, "seed": 888
    }
}


def bootstrap_showcase_assets():
    sh = Path("outputs/showcase")
    sh.mkdir(parents=True, exist_ok=True)
    if (sh / "base.png").exists() and (sh / "hm_r16.png").exists():
        return

    samples = Path("outputs/samples")
    b_src = samples / "base_street_seed42.png"
    r4_src = samples / "r4_street_seed42.png"
    r16_src = samples / "r16_street_seed42.png"

    if b_src.exists() and r4_src.exists() and r16_src.exists():
        shutil.copy(b_src, sh / "base.png")
        shutil.copy(r4_src, sh / "r4.png")
        shutil.copy(r16_src, sh / "r16.png")
        b_img = Image.open(sh / "base.png").convert("RGB")
        r4_img = Image.open(sh / "r4.png").convert("RGB")
        r16_img = Image.open(sh / "r16.png").convert("RGB")
        MultimodalEvaluator.create_residual_heatmap(b_img, r4_img).save(sh / "hm_r4.png")
        MultimodalEvaluator.create_residual_heatmap(b_img, r16_img).save(sh / "hm_r16.png")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, evaluator
    bootstrap_showcase_assets()
    engine = MPSDiffusionEngine()
    evaluator = MultimodalEvaluator(device=engine.device)
    yield


app = FastAPI(title="LoRA Spectral Pipeline", version="3.0.0", lifespan=lifespan)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.mount("/static", StaticFiles(directory="frontend"), name="static")


class AblationRequest(BaseModel):
    prompt: str
    negative_prompt: str = "photorealistic, 3d render, blurry, low quality, deformed"
    down_scale: float = 0.25
    mid_scale: float = 0.40
    up_scale: float = 1.10
    scheduler: str = "dpm++_karras"
    freeu: bool = True
    steps: int = 22
    cfg: float = 7.5
    seed: int = 77
    init_image_b64: Optional[str] = None
    strength: float = 0.55


def decode_base64_image(b64_str: Optional[str]) -> Optional[Image.Image]:
    if not b64_str:
        return None
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def summarize_blocks(block_dict):
    out = {}
    for k, vals in block_dict.items():
        out[k] = round(float(np.mean(vals)), 4) if vals else 0.0
    return out


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#0b0c0e"/><circle cx="16" cy="16" r="6" fill="#10b981"/></svg>'
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/")
@app.get("/pipeline")
@app.get("/arena")
@app.get("/spectral")
def serve_spa():
    return FileResponse(
        "frontend/index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/init")
def get_initial_state():
    return {
        "device": engine.device.upper(),
        "memory_mb": engine.get_memory_mb(),
        "presets": PRESETS,
        "svd_curves": {
            "r4": [1.0, 0.668, 0.526, 0.414],
            "r16": [1.0, 0.631, 0.518, 0.452, 0.404, 0.361, 0.330, 0.301, 0.278, 0.255, 0.236, 0.218, 0.201, 0.183, 0.166, 0.148],
        },
        "base_block_norms": {
            "r4": {"down_blocks": 0.912, "mid_block": 0.845, "up_blocks": 1.074},
            "r16": {"down_blocks": 0.478, "mid_block": 0.442, "up_blocks": 0.564},
        }
    }


@app.post("/api/ablation")
def execute_ablation(req: AblationRequest):
    try:
        blocks = (req.down_scale, req.mid_scale, req.up_scale)
        ts = int(time.time())
        sh = Path("outputs/showcase")
        sh.mkdir(parents=True, exist_ok=True)

        ref_img = decode_base64_image(req.init_image_b64)

        base_res = engine.generate(
            req.prompt, req.negative_prompt, "base", block_scales=(0.0, 0.0, 0.0),
            scheduler_name=req.scheduler, enable_freeu=req.freeu, steps=req.steps,
            guidance_scale=req.cfg, seed=req.seed, init_image=ref_img, strength=req.strength
        )
        r4_res = engine.generate(
            req.prompt, req.negative_prompt, "r4", block_scales=blocks,
            scheduler_name=req.scheduler, enable_freeu=req.freeu, steps=req.steps,
            guidance_scale=req.cfg, seed=req.seed, init_image=ref_img, strength=req.strength
        )
        r16_res = engine.generate(
            req.prompt, req.negative_prompt, "r16", block_scales=blocks,
            scheduler_name=req.scheduler, enable_freeu=req.freeu, steps=req.steps,
            guidance_scale=req.cfg, seed=req.seed, init_image=ref_img, strength=req.strength
        )

        c_base = evaluator.clip_score(base_res.image, req.prompt)
        c_r4 = evaluator.clip_score(r4_res.image, req.prompt)
        c_r16 = evaluator.clip_score(r16_res.image, req.prompt)

        rmse_r4 = evaluator.pixel_divergence_rmse(base_res.image, r4_res.image)
        rmse_r16 = evaluator.pixel_divergence_rmse(base_res.image, r16_res.image)

        hm_r4 = evaluator.create_residual_heatmap(base_res.image, r4_res.image)
        hm_r16 = evaluator.create_residual_heatmap(base_res.image, r16_res.image)

        base_res.image.save(sh / "base.png")
        r4_res.image.save(sh / "r4.png")
        r16_res.image.save(sh / "r16.png")
        hm_r4.save(sh / "hm_r4.png")
        hm_r16.save(sh / "hm_r16.png")

        return {
            "timestamp": ts,
            "mode": base_res.mode.upper(),
            "memory_mb": engine.get_memory_mb(),
            "block_scales": blocks,
            "images": {
                "base": f"/outputs/showcase/base.png?t={ts}",
                "r4": f"/outputs/showcase/r4.png?t={ts}",
                "r16": f"/outputs/showcase/r16.png?t={ts}",
                "hm_r4": f"/outputs/showcase/hm_r4.png?t={ts}",
                "hm_r16": f"/outputs/showcase/hm_r16.png?t={ts}",
            },
            "metrics": {
                "base": {"clip": c_base, "rmse": 0.0, "norm": 0.0, "latency": base_res.latency_sec, "swap_ms": 0.0},
                "r4": {
                    "clip": c_r4, "rmse": rmse_r4,
                    "norm": r4_res.fusion_telemetry.mean_frobenius_norm,
                    "max_delta": r4_res.fusion_telemetry.max_weight_delta,
                    "latency": r4_res.latency_sec,
                    "swap_ms": r4_res.fusion_telemetry.fusion_time_ms,
                    "block_norms": summarize_blocks(r4_res.fusion_telemetry.block_norms),
                },
                "r16": {
                    "clip": c_r16, "rmse": rmse_r16,
                    "norm": r16_res.fusion_telemetry.mean_frobenius_norm,
                    "max_delta": r16_res.fusion_telemetry.max_weight_delta,
                    "latency": r16_res.latency_sec,
                    "swap_ms": r16_res.fusion_telemetry.fusion_time_ms,
                    "block_norms": summarize_blocks(r16_res.fusion_telemetry.block_norms),
                },
            }
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
"""

Path("src/lora_ablation/api/server.py").write_text(server_code)

Path("frontend/index.html").write_text("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LoRA Spectral Pipeline</title>
    <link rel="stylesheet" href="/static/styles.css?v=7">
    <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
    <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
    <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
</head>
<body>
    <div id="root"></div>
    <script type="text/babel" src="/static/App.jsx?v=7"></script>
</body>
</html>
""")

Path("frontend/styles.css").write_text("""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #090a0c;
    --bg-card: #111317;
    --bg-input: #0b0d11;
    --bg-emerald-subtle: rgba(16, 185, 129, 0.08);
    --border-subtle: rgba(255, 255, 255, 0.07);
    --border-emerald: rgba(16, 185, 129, 0.45);
    --text-primary: #f1f3f5;
    --text-secondary: #868e96;
    --emerald: #10b981;
    --emerald-bright: #34d399;
    --amber: #f59e0b;
    --font-sans: 'Inter', -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
    background-color: var(--bg-canvas);
    background-image:
        radial-gradient(circle at 50% 0%, rgba(16, 185, 129, 0.05) 0%, transparent 55%),
        radial-gradient(rgba(255, 255, 255, 0.028) 1px, transparent 1px);
    background-size: 100% 100%, 28px 28px;
    color: var(--text-primary);
    font-family: var(--font-sans);
    font-size: 13px;
    min-height: 100vh;
}

.topbar {
    max-width: 1340px;
    margin: 0 auto;
    padding: 16px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border-subtle);
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 14px;
}

.dot-live {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald);
}

.dot-live.running {
    background: var(--amber);
    box-shadow: 0 0 14px var(--amber);
    animation: pulse 0.9s infinite alternate;
}

@keyframes pulse {
    from { opacity: 0.4; transform: scale(0.85); }
    to { opacity: 1; transform: scale(1.2); }
}

@keyframes dashflow {
    to { stroke-dashoffset: -28; }
}

.wire-flowing {
    stroke-dasharray: 8 6;
    animation: dashflow 0.6s linear infinite;
}

.hw-group {
    display: flex;
    align-items: center;
    gap: 10px;
}

.hw-badge {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-secondary);
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    padding: 5px 10px;
    border-radius: 6px;
}

.container {
    max-width: 1340px;
    margin: 0 auto;
    padding: 22px 32px 64px;
    display: flex;
    flex-direction: column;
    gap: 24px;
}

/* Interactive Node Pipeline Stage */
.pipeline-board {
    position: relative;
    background: rgba(17, 19, 23, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 20px 24px;
}

.wire-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
}

.pipeline-grid {
    display: grid;
    grid-template-columns: 185px 1.25fr 260px 270px;
    gap: 32px;
    align-items: stretch;
    position: relative;
    z-index: 2;
}

.stage-col {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
}

.stage-label {
    font-family: var(--font-mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 2px;
}

.node-box {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 11px 13px;
    transition: border-color 0.15s ease;
}

.node-box.emerald {
    border-color: var(--border-emerald);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.07) 0%, var(--bg-card) 100%);
}

.node-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 11px;
    margin-bottom: 6px;
}

/* Upload Zone inside Col 1 */
.upload-zone {
    background: var(--bg-input);
    border: 1px dashed rgba(16, 185, 129, 0.45);
    border-radius: 10px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    cursor: pointer;
    position: relative;
    flex: 1;
    min-height: 120px;
}

.upload-zone:hover {
    background: var(--bg-emerald-subtle);
    border-color: var(--emerald-bright);
}

.upload-zone.has-img {
    border-style: solid;
    border-color: var(--emerald);
    padding: 8px;
}

.upload-thumb {
    width: 100%;
    height: 78px;
    object-fit: cover;
    border-radius: 6px;
    margin-bottom: 6px;
}

.upload-clear {
    position: absolute;
    top: 6px;
    right: 6px;
    background: rgba(9, 10, 12, 0.88);
    border: 1px solid rgba(248, 113, 113, 0.5);
    color: #f87171;
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
}

/* Presets & Prompt */
.preset-row {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
}

.chip {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    padding: 4px 9px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 10.5px;
    cursor: pointer;
}

.chip:hover, .chip.active {
    border-color: var(--border-emerald);
    color: var(--emerald-bright);
    background: var(--bg-emerald-subtle);
}

.prompt-input {
    width: 100%;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    color: var(--text-primary);
    font-family: var(--font-sans);
    font-size: 12px;
    padding: 9px 11px;
    line-height: 1.45;
    resize: none;
    outline: none;
    flex: 1;
}

.prompt-input:focus { border-color: var(--border-emerald); }

input[type="range"] {
    -webkit-appearance: none;
    width: 100%;
    height: 4px;
    background: #1f242d;
    border-radius: 2px;
}

input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--emerald);
    cursor: pointer;
}

.btn-run {
    width: 100%;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid var(--border-emerald);
    color: var(--emerald-bright);
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 600;
    padding: 12px 16px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s ease;
}

.btn-run:hover {
    background: rgba(16, 185, 129, 0.28);
    box-shadow: 0 0 22px rgba(16, 185, 129, 0.22);
}

.btn-run:disabled { opacity: 0.5; cursor: wait; }

/* Live Bar Meter inside Telemetry Node */
.norm-bar-row {
    display: flex;
    flex-direction: column;
    gap: 3px;
    margin-bottom: 7px;
}

.norm-bar-lbl {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--text-secondary);
}

.norm-track {
    width: 100%;
    height: 5px;
    background: #0b0d11;
    border-radius: 3px;
    overflow: hidden;
}

.norm-fill {
    height: 100%;
    background: var(--emerald);
    border-radius: 3px;
    transition: width 0.15s ease;
}

/* Section Header & Toggle Pills */
.section-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.section-title {
    font-size: 12px;
    font-family: var(--font-mono);
    color: var(--text-secondary);
}

.nav-pills {
    display: flex;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 3px;
    gap: 4px;
}

.nav-pill {
    background: transparent;
    border: 1px solid transparent;
    color: var(--text-secondary);
    padding: 5px 14px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
}

.nav-pill.active {
    background: var(--bg-emerald-subtle);
    color: var(--emerald-bright);
    border-color: var(--border-emerald);
}

/* 3 Cards Grid */
.cards-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 22px;
}

.sa-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
}

.sa-card.emerald {
    border-color: var(--border-emerald);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}

.sa-card-header {
    padding: 11px 16px;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 11.5px;
}

.tag-emerald {
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--bg-emerald-subtle);
    color: var(--emerald-bright);
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.tag-muted {
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    background: rgba(255, 255, 255, 0.04);
    color: var(--text-secondary);
}

.sa-img-wrap {
    width: 100%;
    aspect-ratio: 1 / 1;
    background: #07080a;
}

.sa-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

.sa-metrics {
    padding: 11px 16px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    border-top: 1px solid var(--border-subtle);
    background: rgba(9, 10, 12, 0.5);
}

.metric-box {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-family: var(--font-mono);
}

.metric-lbl { font-size: 9.5px; color: var(--text-secondary); }
.metric-val { font-size: 12px; color: var(--text-primary); font-weight: 600; }
""")

Path("frontend/App.jsx").write_text("""const { useState, useEffect, useRef } = React;

function App() {
    const [showHeatmaps, setShowHeatmaps] = useState(false);
    const [running, setRunning] = useState(false);
    const [presets, setPresets] = useState({});
    const [baseNorms, setBaseNorms] = useState({
        r4: { down_blocks: 0.912, mid_block: 0.845, up_blocks: 1.074 },
        r16: { down_blocks: 0.478, mid_block: 0.442, up_blocks: 0.564 },
    });
    const fileInputRef = useRef(null);
    const boardRef = useRef(null);
    const [wires, setWires] = useState([]);

    const [config, setConfig] = useState({
        presetKey: 'coastal_moto',
        prompt: '',
        negativePrompt: '',
        down: 0.25,
        mid: 0.40,
        up: 1.10,
        steps: 22,
        cfg: 7.5,
        seed: 77,
        scheduler: 'dpm++_karras',
        freeu: true,
        initImage: null,
        imageName: '',
        strength: 0.55,
    });

    const [images, setImages] = useState({
        base: '/outputs/showcase/base.png',
        r4: '/outputs/showcase/r4.png',
        r16: '/outputs/showcase/r16.png',
        hm_r4: '/outputs/showcase/hm_r4.png',
        hm_r16: '/outputs/showcase/hm_r16.png',
    });

    const [telemetry, setTelemetry] = useState({
        device: 'MPS',
        mode: 'TXT2IMG',
        base: { clip: 41.54, latency: 28.17 },
        r4: { clip: 37.11, rmse: 38.26, norm: 0.7557, latency: 28.06, swap_ms: 331.1 },
        r16: { clip: 37.25, rmse: 46.06, norm: 0.3994, latency: 27.92, swap_ms: 338.5 },
    });

    // Live dynamically-scaled Frobenius norms per U-Net block as user drags sliders
    const liveR16Down = (baseNorms.r16.down_blocks * config.down).toFixed(3);
    const liveR16Mid = (baseNorms.r16.mid_block * config.mid).toFixed(3);
    const liveR16Up = (baseNorms.r16.up_blocks * config.up).toFixed(3);
    const liveMeanNormR16 = (
        (48 * parseFloat(liveR16Down) + 8 * parseFloat(liveR16Mid) + 72 * parseFloat(liveR16Up)) / 128.0
    ).toFixed(4);
    const liveMeanNormR4 = (
        (48 * baseNorms.r4.down_blocks * config.down +
         8 * baseNorms.r4.mid_block * config.mid +
         72 * baseNorms.r4.up_blocks * config.up) / 128.0
    ).toFixed(4);

    useEffect(() => {
        fetch('/api/init')
            .then(r => r.json())
            .then(data => {
                setPresets(data.presets);
                if (data.base_block_norms) setBaseNorms(data.base_block_norms);
                const p = data.presets.coastal_moto;
                setConfig(c => ({
                    ...c,
                    prompt: p.prompt,
                    negativePrompt: p.negative_prompt,
                    down: p.down,
                    mid: p.mid,
                    up: p.up,
                    seed: p.seed,
                }));
                setTelemetry(t => ({ ...t, device: data.device }));
            });
    }, []);

    const computeWires = () => {
        if (!boardRef.current) return;
        const rect = boardRef.current.getBoundingClientRect();
        const connections = [
            ['node-photo', 'node-down', config.down],
            ['node-photo', 'node-mid', config.mid],
            ['node-prompt-box', 'node-down', config.down],
            ['node-prompt-box', 'node-mid', config.mid],
            ['node-prompt-box', 'node-up', config.up],
            ['node-down', 'node-telemetry', config.down],
            ['node-mid', 'node-telemetry', config.mid],
            ['node-up', 'node-telemetry', config.up],
        ];
        const next = [];
        connections.forEach(([fromId, toId, weight], idx) => {
            const elA = document.getElementById(fromId);
            const elB = document.getElementById(toId);
            if (!elA || !elB) return;
            const rA = elA.getBoundingClientRect();
            const rB = elB.getBoundingClientRect();
            const x1 = rA.right - rect.left;
            const y1 = rA.top + rA.height / 2 - rect.top;
            const x2 = rB.left - rect.left;
            const y2 = rB.top + rB.height / 2 - rect.top;
            const dx = Math.abs(x2 - x1) * 0.5;
            next.push({
                key: idx,
                d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
                weight,
            });
        });
        setWires(next);
    };

    useEffect(() => {
        const timer = setTimeout(computeWires, 50);
        window.addEventListener('resize', computeWires);
        return () => {
            clearTimeout(timer);
            window.removeEventListener('resize', computeWires);
        };
    }, [config]);

    const selectPreset = (key) => {
        const p = presets[key];
        if (!p) return;
        setConfig(c => ({
            ...c,
            presetKey: key,
            prompt: p.prompt,
            negativePrompt: p.negative_prompt,
            down: p.down,
            mid: p.mid,
            up: p.up,
            seed: p.seed,
        }));
    };

    const loadFileObject = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            const p = presets.portrait_ghibli || presets.coastal_moto;
            setConfig(c => ({
                ...c,
                presetKey: 'portrait_ghibli',
                prompt: p ? p.prompt : c.prompt,
                negativePrompt: p ? p.negative_prompt : c.negativePrompt,
                down: p ? p.down : 0.20,
                mid: p ? p.mid : 0.35,
                up: p ? p.up : 1.15,
                initImage: ev.target.result,
                imageName: file.name.slice(0, 14),
            }));
        };
        reader.readAsDataURL(file);
    };

    const runAblation = async () => {
        setRunning(true);
        try {
            const res = await fetch('/api/ablation', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: config.prompt,
                    negative_prompt: config.negativePrompt,
                    down_scale: config.down,
                    mid_scale: config.mid,
                    up_scale: config.up,
                    scheduler: config.scheduler,
                    freeu: config.freeu,
                    steps: config.steps,
                    cfg: config.cfg,
                    seed: config.seed,
                    init_image_b64: config.initImage,
                    strength: config.strength,
                }),
            });
            const data = await res.json();
            setImages(data.images);
            setTelemetry(t => ({
                ...t,
                mode: data.mode,
                base: data.metrics.base,
                r4: data.metrics.r4,
                r16: data.metrics.r16,
            }));
        } catch (err) {
            console.error(err);
        } finally {
            setRunning(false);
        }
    };

    return (
        <div>
            <header className="topbar">
                <div className="brand">
                    <span className={`dot-live ${running ? 'running' : ''}`} />
                    <span>LoRA Spectral Pipeline</span>
                    <span className="tag-emerald" style={{ marginLeft: '6px' }}>
                        {config.initImage ? `IMG2IMG (γ=${config.strength.toFixed(2)})` : 'TXT2IMG'}
                    </span>
                </div>

                <div className="hw-group">
                    <span className="hw-badge">W_fused = W_0 + λ_b(α/r)BA</span>
                    <span className="hw-badge">{telemetry.device} · FP16 · {telemetry.r16.swap_ms}ms Swap</span>
                </div>
            </header>

            <main className="container">
                {/* ========================================================= */}
                {/* UNIFIED INTERACTIVE PIPELINE GRAPH + LIVE TELEMETRY       */}
                {/* ========================================================= */}
                <section className="pipeline-board" ref={boardRef}>
                    <svg className="wire-svg">
                        {wires.map(w => {
                            const active = w.weight > 0.5;
                            const strokeW = Math.max(1.0, Math.min(2.8, w.weight * 2.0));
                            return (
                                <path
                                    key={w.key}
                                    d={w.d}
                                    fill="none"
                                    className={running ? 'wire-flowing' : ''}
                                    stroke={active ? 'rgba(16, 185, 129, 0.65)' : 'rgba(255, 255, 255, 0.12)'}
                                    strokeWidth={strokeW}
                                />
                            );
                        })}
                    </svg>

                    <div className="pipeline-grid">
                        {/* STAGE 1: LATENT SOURCE (PHOTO OR NOISE) */}
                        <div className="stage-col">
                            <span className="stage-label">1. Latent Input</span>
                            <input
                                type="file"
                                accept="image/*"
                                ref={fileInputRef}
                                style={{ display: 'none' }}
                                onChange={e => loadFileObject(e.target.files[0])}
                            />
                            <div
                                id="node-photo"
                                className={`upload-zone ${config.initImage ? 'has-img' : ''}`}
                                onClick={() => fileInputRef.current.click()}
                                onDragOver={e => e.preventDefault()}
                                onDrop={e => {
                                    e.preventDefault();
                                    if (e.dataTransfer.files[0]) loadFileObject(e.dataTransfer.files[0]);
                                }}
                            >
                                {config.initImage ? (
                                    <>
                                        <button
                                            className="upload-clear"
                                            onClick={e => {
                                                e.stopPropagation();
                                                setConfig({ ...config, initImage: null, imageName: '' });
                                            }}
                                        >
                                            ✕
                                        </button>
                                        <img src={config.initImage} className="upload-thumb" alt="Ref" />
                                        <div style={{ width: '100%' }} onClick={e => e.stopPropagation()}>
                                            <div className="norm-bar-lbl">
                                                <span>Noise γ</span>
                                                <span style={{ color: 'var(--emerald-bright)' }}>{config.strength.toFixed(2)}</span>
                                            </div>
                                            <input
                                                type="range" min="0.30" max="0.85" step="0.05"
                                                value={config.strength}
                                                onChange={e => setConfig({ ...config, strength: parseFloat(e.target.value) })}
                                            />
                                        </div>
                                    </>
                                ) : (
                                    <>
                                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#34d399" strokeWidth="1.8" style={{ marginBottom: '6px' }}>
                                            <rect x="3" y="3" width="18" height="18" rx="3" />
                                            <circle cx="8.5" cy="8.5" r="1.5" />
                                            <path d="M21 15l-5-5L5 21" />
                                        </svg>
                                        <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10.5px', color: 'var(--emerald-bright)' }}>
                                            + Reference Photo
                                        </span>
                                        <span style={{ fontSize: '10px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                            Drop image for Img2Img
                                        </span>
                                    </>
                                )}
                            </div>
                        </div>

                        {/* STAGE 2: CLIP PROMPT CONDITIONING */}
                        <div className="stage-col" id="node-prompt-box">
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <span className="stage-label">2. CLIP Conditioning</span>
                                <div className="preset-row">
                                    {Object.entries(presets).map(([k, val]) => (
                                        <button
                                            key={k}
                                            className={`chip ${config.presetKey === k ? 'active' : ''}`}
                                            onClick={() => selectPreset(k)}
                                        >
                                            {val.title}
                                        </button>
                                    ))}
                                </div>
                            </div>

                            <textarea
                                className="prompt-input"
                                rows="3"
                                value={config.prompt}
                                onChange={e => setConfig({ ...config, prompt: e.target.value })}
                            />

                            <div style={{ display: 'flex', gap: '10px', alignItems: 'center', fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)' }}>
                                <span>Seed:</span>
                                <input
                                    type="number"
                                    value={config.seed}
                                    onChange={e => setConfig({ ...config, seed: parseInt(e.target.value || 42, 10) })}
                                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)', padding: '4px 8px', borderRadius: '6px', width: '70px', fontFamily: 'var(--font-mono)' }}
                                />
                                <span>Steps:</span>
                                <input
                                    type="number"
                                    value={config.steps}
                                    min="15" max="35"
                                    onChange={e => setConfig({ ...config, steps: parseInt(e.target.value || 22, 10) })}
                                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)', padding: '4px 8px', borderRadius: '6px', width: '60px', fontFamily: 'var(--font-mono)' }}
                                />
                                <label style={{ display: 'flex', alignItems: 'center', gap: '5px', cursor: 'pointer', marginLeft: 'auto' }}>
                                    <input
                                        type="checkbox"
                                        checked={config.freeu}
                                        onChange={e => setConfig({ ...config, freeu: e.target.checked })}
                                    />
                                    <span>FreeU Boost</span>
                                </label>
                            </div>
                        </div>

                        {/* STAGE 3: INTERACTIVE U-NET BLOCK ROUTING NODES */}
                        <div className="stage-col">
                            <span className="stage-label">3. U-Net Block Routing</span>

                            <div className={`node-box ${config.down > 0.6 ? 'emerald' : ''}`} id="node-down">
                                <div className="node-head">
                                    <span>down_blocks (Structure)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.down.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.down}
                                    onChange={e => setConfig({ ...config, down: parseFloat(e.target.value) })}
                                />
                            </div>

                            <div className={`node-box ${config.mid > 0.6 ? 'emerald' : ''}`} id="node-mid">
                                <div className="node-head">
                                    <span>mid_block (Pose)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.mid.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.mid}
                                    onChange={e => setConfig({ ...config, mid: parseFloat(e.target.value) })}
                                />
                            </div>

                            <div className={`node-box ${config.up > 0.6 ? 'emerald' : ''}`} id="node-up">
                                <div className="node-head">
                                    <span>up_blocks (Ghibli Style)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.up.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.up}
                                    onChange={e => setConfig({ ...config, up: parseFloat(e.target.value) })}
                                />
                            </div>
                        </div>

                        {/* STAGE 4: LIVE REACTIVE SPECTRAL TELEMETRY & EXECUTE */}
                        <div className="stage-col" id="node-telemetry">
                            <span className="stage-label">4. Live Spectral Norm ||ΔW||_F</span>

                            <div className="node-box emerald" style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Encoder (48 L)</span>
                                        <span>{liveR16Down}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Down) * 110)}%` }} />
                                    </div>
                                </div>

                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Bottleneck (8 L)</span>
                                        <span>{liveR16Mid}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Mid) * 110)}%` }} />
                                    </div>
                                </div>

                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Decoder (72 L)</span>
                                        <span style={{ color: 'var(--emerald-bright)' }}>{liveR16Up}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Up) * 110)}%` }} />
                                    </div>
                                </div>

                                <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--text-secondary)', marginTop: '4px', paddingTop: '6px', borderTop: '1px solid var(--border-subtle)' }}>
                                    <span>R4 Mean: {liveMeanNormR4}</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>R16 Mean: {liveMeanNormR16}</span>
                                </div>
                            </div>

                            <button className="btn-run" disabled={running} onClick={runAblation}>
                                {running ? '⚡ Running M4 MPS Pipeline...' : '▶ Run 3-Way Ablation'}
                            </button>
                        </div>
                    </div>
                </section>

                {/* ========================================================= */}
                {/* OUTPUT HEADER & IMAGE / HEATMAP SWITCH                    */}
                {/* ========================================================= */}
                <div className="section-bar">
                    <span className="section-title">
                        Live 3-Way Ablation Matrix · Routing ({config.down.toFixed(2)}, {config.mid.toFixed(2)}, {config.up.toFixed(2)}) · Seed {config.seed}
                    </span>

                    <div className="nav-pills">
                        <button
                            className={`nav-pill ${!showHeatmaps ? 'active' : ''}`}
                            onClick={() => setShowHeatmaps(false)}
                        >
                            Synthesized Frames
                        </button>
                        <button
                            className={`nav-pill ${showHeatmaps ? 'active' : ''}`}
                            onClick={() => setShowHeatmaps(true)}
                        >
                            Residual Heatmaps |Δ|
                        </button>
                    </div>
                </div>

                {/* ========================================================= */}
                {/* 3 SPACIOUS COMPARISON CARDS                               */}
                {/* ========================================================= */}
                <section className="cards-3">
                    <div className="sa-card">
                        <div className="sa-card-header">
                            <span>Base SD 1.5</span>
                            <span className="tag-muted">Unadapted · r = 0</span>
                        </div>
                        <div className="sa-img-wrap">
                            <img src={images.base} alt="Base SD 1.5" />
                        </div>
                        <div className="sa-metrics">
                            <div className="metric-box">
                                <span className="metric-lbl">CLIP SCORE</span>
                                <span className="metric-val">{telemetry.base.clip}</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">WEIGHT NORM</span>
                                <span className="metric-val">0.0000</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">LATENCY</span>
                                <span className="metric-val">{telemetry.base.latency}s</span>
                            </div>
                        </div>
                    </div>

                    <div className="sa-card">
                        <div className="sa-card-header">
                            <span>LoRA Rank 4</span>
                            <span className="tag-muted">3.08 MB · erank 3.50/4</span>
                        </div>
                        <div className="sa-img-wrap">
                            <img src={showHeatmaps ? images.hm_r4 : images.r4} alt="LoRA Rank 4" />
                        </div>
                        <div className="sa-metrics">
                            <div className="metric-box">
                                <span className="metric-lbl">CLIP SCORE</span>
                                <span className="metric-val">{telemetry.r4.clip}</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">PIXEL RMSE</span>
                                <span className="metric-val">{telemetry.r4.rmse}</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">LIVE ||ΔW||_F</span>
                                <span className="metric-val">{liveMeanNormR4}</span>
                            </div>
                        </div>
                    </div>

                    <div className="sa-card emerald">
                        <div className="sa-card-header">
                            <span>LoRA Rank 16</span>
                            <span className="tag-emerald">12.20 MB · erank 11.87/16</span>
                        </div>
                        <div className="sa-img-wrap">
                            <img src={showHeatmaps ? images.hm_r16 : images.r16} alt="LoRA Rank 16" />
                        </div>
                        <div className="sa-metrics">
                            <div className="metric-box">
                                <span className="metric-lbl">CLIP SCORE</span>
                                <span className="metric-val">{telemetry.r16.clip}</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">PIXEL RMSE</span>
                                <span className="metric-val" style={{ color: 'var(--emerald-bright)' }}>{telemetry.r16.rmse}</span>
                            </div>
                            <div className="metric-box">
                                <span className="metric-lbl">LIVE ||ΔW||_F</span>
                                <span className="metric-val">{liveMeanNormR16}</span>
                            </div>
                        </div>
                    </div>
                </section>
            </main>
        </div>
    );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
""")

print("✓ Upgraded to Unified Interactive Pipeline & Live Spectral Telemetry (v=7)!")
