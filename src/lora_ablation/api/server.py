import io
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
