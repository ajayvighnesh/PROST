# models/caption_generator.py
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import torch
import logging
from utils.memory_utils import free_memory, print_memory_status
from PIL import Image

logger = logging.getLogger(__name__)

class CaptionGenerator:
    def __init__(self):
        logger.info("Initializing caption generator...")
        # Small model: keep it on the CPU so the 4 GB GPU stays free for Stable Diffusion.
        self.device = "cpu"

        try:
            # Load models with memory optimization
            free_memory()
            self.model = VisionEncoderDecoderModel.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"
            ).to(self.device)

            self.feature_extractor = ViTImageProcessor.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"
            )

            print_memory_status()

        except Exception as e:
            logger.error(f"Error initializing caption generator: {e}")
            raise

    def generate_caption(self, image, prompt=None, emotion=None):
        try:
            # Prepare image
            if isinstance(image, str):
                image = Image.open(image)
            image = image.convert("RGB")

            # Extract features
            pixel_values = self.feature_extractor(
                image, return_tensors="pt"
            ).pixel_values.to(self.device)

            # Generate caption
            with torch.inference_mode():
                output_ids = self.model.generate(
                    pixel_values,
                    max_length=50,
                    num_beams=4,
                    return_dict_in_generate=True
                ).sequences

            # Decode caption
            caption = self.tokenizer.batch_decode(
                output_ids, skip_special_tokens=True
            )[0]

            # Enhance caption
            if prompt or emotion:
                caption = self._enhance_caption(caption, prompt, emotion)

            free_memory()
            return caption

        except Exception as e:
            logger.error(f"Error in caption generation: {e}")
            free_memory()
            return "Error generating caption"

    def _enhance_caption(self, caption, prompt=None, emotion=None):
        enhanced_parts = [caption]

        if emotion:
            emotional_context = f"The scene conveys a feeling of {emotion}"
            enhanced_parts.append(emotional_context)

        if prompt:
            prompt_elements = set(prompt.lower().split()) - set(caption.lower().split())
            if prompt_elements:
                context = f"featuring {', '.join(prompt_elements)}"
                enhanced_parts.append(context)

        return " ".join(enhanced_parts)

    def __del__(self):
        """Cleanup when object is destroyed"""
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'feature_extractor'):
            del self.feature_extractor
        if hasattr(self, 'tokenizer'):
            del self.tokenizer
        free_memory()