# models/image_generator.py
#
# Uses Stable Diffusion 1.5 instead of SDXL so it fits on a 4 GB GPU.
# SDXL needs ~8-10 GB of VRAM and could never load on this machine.

import logging
import os
import uuid
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

logger = logging.getLogger(__name__)

# You can override these without touching the code, e.g. in backend/.env
MODEL_ID = os.getenv("SD_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
IMAGE_SIZE = int(os.getenv("SD_IMAGE_SIZE", "512"))      # 512 is SD 1.5's native size
NUM_STEPS = int(os.getenv("SD_NUM_STEPS", "25"))
GUIDANCE_SCALE = float(os.getenv("SD_GUIDANCE_SCALE", "7.5"))

OUTPUT_DIR = Path("cartoon_output")


class ImageGenerator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        logger.info(f"Loading {MODEL_ID} on {self.device} ({dtype})...")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            use_safetensors=True,
            safety_checker=None,          # saves ~1 GB of memory
            requires_safety_checker=False,
        )

        # Memory savers for small GPUs
        self.pipe.enable_attention_slicing()
        self.pipe.enable_vae_slicing()
        if self.device == "cuda":
            # Keeps only the part of the model that is currently working on the GPU.
            # Slightly slower, but fits comfortably in 4 GB. Do NOT also call .to("cuda").
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cpu")

        self.model_settings = {
            "model_id": MODEL_ID,
            "height": IMAGE_SIZE,
            "width": IMAGE_SIZE,
            "num_inference_steps": NUM_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
        }

        OUTPUT_DIR.mkdir(exist_ok=True)
        logger.info("Image generator ready")

    def enhance_prompt(self, prompt: str, emotion_style: str = "") -> str:
        """emotion_style is the text from EmotionDetector.get_emotion_style()."""
        cartoon_style = ("high quality cartoon illustration, vibrant colors, "
                         "Studio Ghibli inspired, detailed artwork, sharp focus")
        parts = [prompt, cartoon_style]
        if emotion_style:
            parts.append(emotion_style)
        # SD 1.5's text encoder only reads ~77 tokens, so keep this short.
        return ", ".join(parts)

    def get_negative_prompt(self) -> str:
        return ("deformed, distorted, disfigured, poorly drawn, bad anatomy, extra limbs, "
                "missing limbs, mutated hands, extra fingers, blurry, ugly, duplicate, "
                "out of frame, text, watermark")

    def generate(self, prompt: str):
        """Generate one image. Returns (image_path, PIL.Image); (None, None) on failure."""
        try:
            with torch.inference_mode():
                image = self.pipe(
                    prompt=prompt,
                    negative_prompt=self.get_negative_prompt(),
                    num_inference_steps=NUM_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                ).images[0]

            image_path = OUTPUT_DIR / f"scene_{uuid.uuid4().hex[:12]}.png"
            image.save(image_path)
            return str(image_path), image

        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA out of memory during generation. "
                         "Try SD_IMAGE_SIZE=448 or close other GPU programs.")
            torch.cuda.empty_cache()
            return None, None
        except Exception as e:
            logger.exception(f"Image generation error: {e}")
            return None, None
