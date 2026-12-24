from pathlib import Path

engine_code = """import time
import torch
from PIL import Image, ImageOps
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
    PNDMScheduler,
)
from lora_ablation.core.fusion import AlgebraicLoRAFusionEngine, FusionTelemetry


@dataclass
class GenerationResult:
    image: Image.Image
    adapter_id: str
    mode: str
    scheduler_name: str
    freeu_enabled: bool
    seed: int
    steps: int
    guidance_scale: float
    strength: float
    block_scales: Tuple[float, float, float]
    latency_sec: float
    memory_allocated_mb: float
    fusion_telemetry: Optional[FusionTelemetry]


class MPSDiffusionEngine:
    ADAPTER_REGISTRY: Dict[str, Optional[str]] = {
        "base": None,
        "r4": "adapters/r4_lr1e-4",
        "r16": "adapters/r16_lr1e-4",
    }

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        device: Optional[str] = None,
    ):
        if device:
            self.device = device
        elif torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.model_id = model_id

        print(f"[Engine] Initializing {model_id} on backend={self.device} ({self.dtype})...")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
        ).to(self.device)

        self.img2img_pipe = StableDiffusionImg2ImgPipeline(**self.pipe.components)

        self.base_scheduler_config = self.pipe.scheduler.config
        self.set_scheduler("dpm++_karras")

        self.fusion_engine = AlgebraicLoRAFusionEngine(self.pipe.unet, device=self.device)
        self._current_key: str = "base"
        self._current_block_scales: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._freeu_active: bool = False

    def set_scheduler(self, scheduler_name: str = "dpm++_karras") -> None:
        if scheduler_name == "dpm++_karras":
            sched = DPMSolverMultistepScheduler.from_config(
                self.base_scheduler_config, use_karras_sigmas=True
            )
        else:
            sched = PNDMScheduler.from_config(self.base_scheduler_config)
        self.pipe.scheduler = sched
        self.img2img_pipe.scheduler = sched
        self.active_scheduler = scheduler_name

    def set_freeu(self, enabled: bool) -> None:
        if enabled == self._freeu_active:
            return
        try:
            if enabled and hasattr(self.pipe, "enable_freeu"):
                self.pipe.enable_freeu(s1=0.9, s2=0.2, b1=1.15, b2=1.25)
                self._freeu_active = True
            elif not enabled and hasattr(self.pipe, "disable_freeu"):
                self.pipe.disable_freeu()
                self._freeu_active = False
        except Exception:
            self._freeu_active = False

    def get_memory_mb(self) -> float:
        if self.device == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
        if self.device == "cuda":
            return round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        return 0.0

    @staticmethod
    def _resize_preserve_aspect(img: Image.Image, base_dim: int = 512) -> Image.Image:
        w, h = img.size
        if h > w:
            new_w = base_dim
            new_h = int(round((h / w) * base_dim / 64.0)) * 64
            new_h = max(base_dim, min(704, new_h))
        elif w > h:
            new_h = base_dim
            new_w = int(round((w / h) * base_dim / 64.0)) * 64
            new_w = max(base_dim, min(704, new_w))
        else:
            new_w, new_h = base_dim, base_dim
        return ImageOps.fit(img.convert("RGB"), (new_w, new_h), Image.Resampling.LANCZOS)

    def switch_adapter(
        self,
        adapter_id: str,
        lora_scale: float = 1.0,
        block_scales: Optional[Tuple[float, float, float]] = None,
        compute_svd: bool = False,
    ) -> Optional[FusionTelemetry]:
        if adapter_id not in self.ADAPTER_REGISTRY:
            raise ValueError(f"Unknown adapter_id '{adapter_id}'")

        target_path = self.ADAPTER_REGISTRY[adapter_id]
        if target_path is None:
            self.fusion_engine.restore_base_weights()
            self._current_key = "base"
            self._current_block_scales = (0.0, 0.0, 0.0)
            return None

        eff_blocks = block_scales if block_scales is not None else (lora_scale, lora_scale, lora_scale)
        telemetry = self.fusion_engine.fuse_adapter(
            target_path, scale=lora_scale, block_scales=eff_blocks, compute_svd=compute_svd
        )
        self._current_key = adapter_id
        self._current_block_scales = eff_blocks
        return telemetry

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, deformed, artifacts, watermark",
        adapter_id: str = "r16",
        lora_scale: float = 1.0,
        block_scales: Optional[Tuple[float, float, float]] = None,
        scheduler_name: str = "dpm++_karras",
        enable_freeu: bool = False,
        steps: int = 22,
        guidance_scale: float = 7.5,
        seed: int = 77,
        init_image: Optional[Image.Image] = None,
        strength: float = 0.68,
    ) -> GenerationResult:
        if scheduler_name != self.active_scheduler:
            self.set_scheduler(scheduler_name)

        self.set_freeu(enable_freeu)

        target_blocks = block_scales if block_scales is not None else (lora_scale, lora_scale, lora_scale)
        if adapter_id != self._current_key or target_blocks != self._current_block_scales:
            telemetry = self.switch_adapter(adapter_id, lora_scale=lora_scale, block_scales=target_blocks)
        else:
            telemetry = self.fusion_engine.last_telemetry if adapter_id != "base" else None

        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        if self.device == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        if init_image is not None:
            mode = "img2img"
            ref_resized = self._resize_preserve_aspect(init_image, base_dim=512)
            # Compensate schedule truncation so U-Net runs full active denoising steps
            eff_steps = max(28, int(round(steps / max(strength, 0.35))))
            img = self.img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=ref_resized,
                strength=float(strength),
                num_inference_steps=eff_steps,
                guidance_scale=float(max(guidance_scale, 8.5)),
                generator=generator,
            ).images[0]
        else:
            mode = "txt2img"
            img = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                generator=generator,
                height=512,
                width=512,
            ).images[0]

        if self.device == "mps":
            torch.mps.synchronize()
        latency = round(time.perf_counter() - t0, 2)

        return GenerationResult(
            image=img,
            adapter_id=adapter_id,
            mode=mode,
            scheduler_name=scheduler_name,
            freeu_enabled=self._freeu_active,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            strength=strength if init_image is not None else 1.0,
            block_scales=target_blocks if adapter_id != "base" else (0.0, 0.0, 0.0),
            latency_sec=latency,
            memory_allocated_mb=self.get_memory_mb(),
            fusion_telemetry=telemetry,
        )
"""

Path("src/lora_ablation/core/engine.py").write_text(engine_code)

# Update CSS so portrait images never get cropped inside the 3 comparison cards
css_path = Path("frontend/styles.css")
css_text = css_path.read_text().replace(
    ".sa-img-wrap {\n    width: 100%;\n    aspect-ratio: 1 / 1;\n    background: #07080a;\n}\n\n.sa-img-wrap img {\n    width: 100%;\n    height: 100%;\n    object-fit: cover;\n    display: block;\n}",
    ".sa-img-wrap {\n    width: 100%;\n    background: #07080a;\n    display: flex;\n    align-items: center;\n    justify-content: center;\n}\n\n.sa-img-wrap img {\n    width: 100%;\n    height: auto;\n    max-height: 540px;\n    object-fit: contain;\n    display: block;\n}"
)
css_path.write_text(css_text)

# Update App.jsx default Img2Img strength and auto-routing on upload
app_path = Path("frontend/App.jsx")
app_text = app_path.read_text().replace(
    "strength: 0.55,",
    "strength: 0.68,"
).replace(
    "down: p ? p.down : 0.20,\n                mid: p ? p.mid : 0.35,\n                up: p ? p.up : 1.15,",
    "down: 0.85,\n                mid: 0.95,\n                up: 1.25,\n                strength: 0.68,"
)
app_path.write_text(app_text)

idx_path = Path("frontend/index.html")
idx_path.write_text(idx_path.read_text().replace("?v=7", "?v=8"))

print("✓ Fixed Img2Img aspect ratio (uncropped 512x704), active step scaling, and style routing (v=8)!")
