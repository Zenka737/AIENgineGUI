"""Обёртка над diffusers для генерации изображений по текстовому промпту."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

DEFAULT_MODELS = [
    "stabilityai/sd-turbo",
    "stabilityai/stable-diffusion-2-1",
    "runwayml/stable-diffusion-v1-5",
]


@dataclass
class GenerateConfig:
    model_id: str = "stabilityai/sd-turbo"
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 4
    guidance_scale: float = 0.0
    width: int = 512
    height: int = 512
    seed: Optional[int] = None


class ImageGenerator:
    """Ленивая загрузка пайплайна diffusers, чтобы GUI не тянул torch/diffusers,
    пока пользователь не открыл вкладку генерации."""

    def __init__(self) -> None:
        self._pipe = None
        self._model_id: Optional[str] = None

    def _get_device_and_dtype(self):
        if torch.cuda.is_available():
            return torch.device("cuda"), torch.float16
        if torch.backends.mps.is_available():
            return torch.device("mps"), torch.float32
        return torch.device("cpu"), torch.float32

    def _ensure_pipeline(self, model_id: str):
        from diffusers import AutoPipelineForText2Image

        if self._pipe is not None and self._model_id == model_id:
            return self._pipe

        device, dtype = self._get_device_and_dtype()
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
        pipe = pipe.to(device)
        self._pipe = pipe
        self._model_id = model_id
        return pipe

    def generate(self, config: GenerateConfig):
        pipe = self._ensure_pipeline(config.model_id)

        generator = None
        if config.seed is not None:
            device, _ = self._get_device_and_dtype()
            generator = torch.Generator(device=device).manual_seed(config.seed)

        result = pipe(
            prompt=config.prompt,
            negative_prompt=config.negative_prompt or None,
            num_inference_steps=config.steps,
            guidance_scale=config.guidance_scale,
            width=config.width,
            height=config.height,
            generator=generator,
        )
        return result.images[0]

    @staticmethod
    def save_image(image, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
