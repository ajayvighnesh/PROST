from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import logging
import os
from typing import Optional, Dict, Any, List
import base64
from datetime import datetime, timedelta
import time
import multiprocessing
from PIL import Image
import torch
import traceback
from pathlib import Path
from contextlib import contextmanager
import threading
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import sys

# Load backend/.env before the models read their settings
from dotenv import load_dotenv
load_dotenv()

# Import utilities and models
from utils.memory_utils import free_memory, print_memory_status, get_gpu_memory_info, get_system_memory_info
from models.emotion_detector import EmotionDetector
from models.image_generator import ImageGenerator
from models.caption_generator import CaptionGenerator
from models.coherence_checker import CoherenceChecker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set environment variables for better stability
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
# CUDA_LAUNCH_BLOCKING=1 removed: it is only for debugging and slows every GPU call down
os.environ['DIFFUSERS_VERBOSITY'] = 'info'

# Memory management context
@contextmanager
def memory_management():
    """Context manager for memory management"""
    try:
        free_memory()
        print_memory_status()
        yield
    finally:
        free_memory()
        print_memory_status()

class MemoryMonitor(threading.Thread):
    """Background thread for monitoring memory usage"""
    def __init__(self, interval=30):
        super().__init__()
        self.interval = interval
        self._stop_event = threading.Event()
        self.daemon = True

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            try:
                gpu_info = get_gpu_memory_info()
                sys_info = get_system_memory_info()

                if gpu_info and gpu_info['free'] < 1000:  # Less than 1GB free
                    logger.warning("Low GPU memory detected, triggering cleanup")
                    free_memory()

                if sys_info and sys_info['available'] < 2000:  # Less than 2GB available
                    logger.warning("Low system memory detected")

                time.sleep(self.interval)
            except Exception as e:
                logger.error(f"Error in memory monitor: {e}")

class SceneRequest(BaseModel):
    prompt: str
    previous_scene: Optional[Dict[str, Any]] = None
    style_preferences: Optional[Dict[str, Any]] = None
    max_retries: Optional[int] = 3
    timeout: Optional[int] = 60
    skip_coherence: bool = False  # set when the user picks "Continue anyway"

class CoherenceRequest(BaseModel):
    previous_scene: Dict[str, Any]
    new_prompt: str

class GenerationResponse(BaseModel):
    status: str
    image_path: Optional[str] = None
    image: Optional[str] = None  # base64 PNG, used by the frontend
    caption: Optional[str] = None
    emotion: Optional[str] = None
    confidence: Optional[float] = None
    generation_time: Optional[float] = None
    enhanced_prompt: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class APIConfig(BaseModel):
    max_concurrent_generations: int = 1  # a 4 GB GPU can only run one generation at a time
    request_timeout: int = 60
    cleanup_interval: int = 3600  # 1 hour
    max_retries: int = 3

class GlobalState:
    def __init__(self):
        self.emotion_detector = None
        self.image_generator = None
        self.caption_generator = None
        self.coherence_checker = None
        self.memory_monitor = None
        self.generation_semaphore = asyncio.Semaphore(APIConfig().max_concurrent_generations)
        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.active_generations = set()

app = FastAPI(
    title="Scene Generation API",
    description="API for generating and managing cartoon scenes",
    version="1.0.0"
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
state = GlobalState()

async def initialize_models():
    """Initialize all models with proper memory management"""
    try:
        with memory_management():
            logger.info("Initializing models...")

            # Check available memory before initialization
            gpu_info = get_gpu_memory_info()
            if gpu_info and gpu_info['free'] < 4000:
                logger.warning("Low GPU memory for model initialization")

            # Initialize models with error handling and memory management
            models_to_init = [
                ('emotion_detector', EmotionDetector),
                ('image_generator', ImageGenerator),
                ('caption_generator', CaptionGenerator),
                ('coherence_checker', CoherenceChecker)
            ]

            for model_name, model_class in models_to_init:
                try:
                    with memory_management():
                        model_instance = model_class()
                        setattr(state, model_name, model_instance)
                        logger.info(f"{model_name} initialized")
                except Exception as e:
                    logger.error(f"Error initializing {model_name}: {e}")
                    setattr(state, model_name, None)

            # Start memory monitor
            state.memory_monitor = MemoryMonitor()
            state.memory_monitor.start()

    except Exception as e:
        logger.error(f"Error during model initialization: {e}")
        logger.error(traceback.format_exc())
        raise

async def cleanup_old_files(background_tasks: BackgroundTasks):
    """Clean up old generated files from local storage"""
    def cleanup():
        try:
            output_dir = Path("cartoon_output")
            if output_dir.exists():
                current_time = time.time()
                for file in output_dir.glob("*"):
                    if current_time - file.stat().st_mtime > APIConfig().cleanup_interval:
                        try:
                            file.unlink()
                            logger.info(f"Cleaned up local file: {file}")
                        except Exception as e:
                            logger.error(f"Error deleting local file {file}: {e}")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    background_tasks.add_task(cleanup)

@app.post("/generate-scene", response_model=GenerationResponse)
async def generate_scene(request: SceneRequest, background_tasks: BackgroundTasks):
    """Generate a scene based on the provided prompt"""
    async with state.generation_semaphore:
        try:
            with memory_management():
                logger.info(f"Generating scene for prompt: {request.prompt}")
                start_time = time.time()

                # Check memory availability
                gpu_info = get_gpu_memory_info()
                if gpu_info and gpu_info['free'] < 2000:
                    logger.warning("Low GPU memory before generation")
                    free_memory()

                # Verify models are initialized
                if not all([state.emotion_detector, state.image_generator, state.caption_generator]):
                    raise HTTPException(
                        status_code=503,
                        detail="Some required models are not initialized"
                    )

                # Check coherence if there's a previous scene
                if request.previous_scene and state.coherence_checker and not request.skip_coherence:
                    try:
                        with memory_management():
                            is_coherent, coherence_score, feedback = state.coherence_checker.check_coherence(
                                request.previous_scene,
                                request.prompt
                            )

                            if not is_coherent:
                                return GenerationResponse(
                                    status="coherence_check_failed",
                                    error_message=feedback,
                                    metadata={"coherence_score": coherence_score}
                                )
                    except Exception as e:
                        logger.warning(f"Coherence check failed: {e}")

                # Process generation with memory management
                try:
                    # Emotion detection (returns a (label, score) tuple)
                    with memory_management():
                        emotion, confidence = state.emotion_detector.detect_emotion(request.prompt)
                        logger.info(f"Detected emotion: {emotion} (confidence: {confidence:.2f})")

                    # Image generation
                    with memory_management():
                        emotion_style = state.emotion_detector.get_emotion_style(emotion)
                        enhanced_prompt = state.image_generator.enhance_prompt(request.prompt, emotion_style)
                        logger.info(f"Enhanced prompt: {enhanced_prompt}")

                        image_path, image = await asyncio.get_event_loop().run_in_executor(
                            state.thread_pool,
                            state.image_generator.generate,
                            enhanced_prompt
                        )

                        if not image_path:
                            raise ValueError("Image generation failed - see app.log for the reason")

                        # The frontend shows the image inline, so send it as base64
                        with open(image_path, "rb") as f:
                            image_b64 = base64.b64encode(f.read()).decode("utf-8")

                    # Caption generation
                    with memory_management():
                        caption = state.caption_generator.generate_caption(
                            image,
                            prompt=request.prompt,
                            emotion=emotion
                        )

                except Exception as e:
                    logger.error(f"Error during generation process: {e}")
                    raise

                generation_time = time.time() - start_time
                logger.info(f"Scene generated in {generation_time:.2f} seconds")

                # Schedule cleanup
                await cleanup_old_files(background_tasks)

                return GenerationResponse(
                    status="success",
                    image_path=image_path,
                    image=image_b64,
                    caption=caption,
                    emotion=emotion,
                    confidence=confidence,
                    generation_time=generation_time,
                    enhanced_prompt=enhanced_prompt,
                    metadata={
                        "device": state.image_generator.device,
                        "model_settings": state.image_generator.model_settings
                    }
                )

        except Exception as e:
            logger.error(f"Error in generate_scene: {str(e)}")
            logger.error(traceback.format_exc())
            free_memory()
            return GenerationResponse(
                status="error",
                error_message=str(e)
            )

@app.post("/check-coherence")
async def check_coherence(request: CoherenceRequest):
    """Check coherence between scenes"""
    try:
        with memory_management():
            if not state.coherence_checker:
                return {
                    "isCoherent": True,
                    "coherence_score": 1.0,
                    "feedback": "Coherence checker not available"
                }

            is_coherent, coherence_score, feedback = state.coherence_checker.check_coherence(
                request.previous_scene,
                request.new_prompt
            )

            return {
                "isCoherent": is_coherent,
                "coherence_score": coherence_score,
                "feedback": feedback
            }
    except Exception as e:
        logger.error(f"Error checking coherence: {str(e)}")
        free_memory()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory-status")
async def memory_status():
    """Get current memory status"""
    try:
        with memory_management():
            return {
                "status": "ok",
                "gpu_memory": get_gpu_memory_info(),
                "system_memory": get_system_memory_info(),
                "active_generations": len(state.active_generations)
            }
    except Exception as e:
        logger.error(f"Error getting memory status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        with memory_management():
            return {
                "status": "healthy",
                "models": {
                    "emotion_detector": state.emotion_detector is not None,
                    "image_generator": state.image_generator is not None,
                    "caption_generator": state.caption_generator is not None,
                    "coherence_checker": state.coherence_checker is not None
                },
                "memory_status": {
                    "gpu": get_gpu_memory_info(),
                    "system": get_system_memory_info()
                },
                "active_generations": len(state.active_generations),
                "uptime": time.time() - app.state.start_time
            }
    except Exception as e:
        logger.error(f"Error in health check: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Middleware to add processing time header"""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

@app.on_event("startup")
async def startup_event():
    """Initialize models and state on application startup"""
    app.state.start_time = time.time()
    await initialize_models()

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown"""
    logger.info("Shutting down application - cleaning up resources...")

    # Stop memory monitor
    if state.memory_monitor:
        state.memory_monitor.stop()
        state.memory_monitor.join()

    # Shutdown thread pool
    state.thread_pool.shutdown(wait=True)

    with memory_management():
        # Clean up models
        for model_name in ['emotion_detector', 'image_generator', 'caption_generator', 'coherence_checker']:
            if hasattr(state, model_name) and getattr(state, model_name) is not None:
                delattr(state, model_name)

        logger.info("Cleanup completed")

@app.get("/model-info")
async def get_model_info():
    """Get information about loaded models and their configurations"""
    try:
        return {
            "emotion_detector": {
                "loaded": state.emotion_detector is not None,
                "device": getattr(state.emotion_detector, 'device', None),
                "model_type": getattr(state.emotion_detector, 'model_type', None)
            },
            "image_generator": {
                "loaded": state.image_generator is not None,
                "device": getattr(state.image_generator, 'device', None),
                "model_settings": getattr(state.image_generator, 'model_settings', None)
            },
            "caption_generator": {
                "loaded": state.caption_generator is not None,
                "device": getattr(state.caption_generator, 'device', None)
            },
            "coherence_checker": {
                "loaded": state.coherence_checker is not None,
                "device": getattr(state.coherence_checker, 'device', None)
            }
        }
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/cleanup")
async def trigger_cleanup(background_tasks: BackgroundTasks):
    """Manually trigger cleanup of old files"""
    try:
        await cleanup_old_files(background_tasks)
        return {"status": "cleanup_initiated"}
    except Exception as e:
        logger.error(f"Error triggering cleanup: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/free-memory")
async def trigger_memory_cleanup():
    """Manually trigger memory cleanup"""
    try:
        with memory_management():
            free_memory()
            return {
                "status": "success",
                "gpu_memory": get_gpu_memory_info(),
                "system_memory": get_system_memory_info()
            }
    except Exception as e:
        logger.error(f"Error in memory cleanup: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/system-info")
async def get_system_info():
    """Get detailed system information"""
    try:
        gpu_info = get_gpu_memory_info()
        sys_info = get_system_memory_info()

        return {
            "gpu": {
                "info": gpu_info,
                "cuda_available": torch.cuda.is_available(),
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
                "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None
            },
            "system": sys_info,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "api_config": APIConfig().dict()
        }
    except Exception as e:
        logger.error(f"Error getting system info: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    multiprocessing.freeze_support()
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)