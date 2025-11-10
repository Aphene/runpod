#!/usr/bin/env python3
"""
RunPod Serverless Handler for Hunyuan3D-2
Supports text-to-3D and image-to-3D generation
"""

import runpod
import torch
import os
import sys
import json
import base64
import traceback
import logging
from io import BytesIO
from pathlib import Path
from typing import Dict, Any, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add Hunyuan3D to path
sys.path.append('/workspace/Hunyuan3D-2')

# Configure GPU
torch.cuda.empty_cache()
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95)
    logger.info(f"CUDA available: {torch.cuda.get_device_name()}")
    logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Global model cache
models = {}

def get_model(model_type: str = "standard") -> Any:
    """
    Load and cache models

    Args:
        model_type: One of "standard", "mini", or "mv"

    Returns:
        Loaded model pipeline
    """
    global models

    if model_type in models:
        logger.info(f"Using cached {model_type} model")
        return models[model_type]

    logger.info(f"Loading {model_type} model...")

    try:
        from diffusers import DiffusionPipeline
        from huggingface_hub import snapshot_download

        model_configs = {
            "standard": {
                "path": "/workspace/models/hunyuan3d-2",
                "hf_repo": "tencent/Hunyuan3D-2"
            },
            "mini": {
                "path": "/workspace/models/hunyuan3d-2mini",
                "hf_repo": "tencent/Hunyuan3D-2mini"
            },
            "mv": {
                "path": "/workspace/models/hunyuan3d-2mv",
                "hf_repo": "tencent/Hunyuan3D-2mv"
            }
        }

        config = model_configs.get(model_type, model_configs["standard"])
        model_path = config["path"]

        # Download model if not present (for mini/mv models not pre-baked)
        if not os.path.exists(model_path):
            logger.info(f"Model not found locally. Downloading {model_type} model from HuggingFace...")
            logger.warning("This is a one-time download and may take 5-10 minutes.")
            snapshot_download(
                config["hf_repo"],
                local_dir=model_path,
                local_dir_use_symlinks=False,
                resume_download=True
            )
            logger.info(f"Model downloaded successfully to {model_path}")

        # Load with optimizations
        pipe = DiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            device_map="auto"
        )

        # Enable optimizations
        if hasattr(pipe, 'enable_xformers_memory_efficient_attention'):
            pipe.enable_xformers_memory_efficient_attention()
            logger.info("XFormers memory efficient attention enabled")

        if hasattr(pipe, 'enable_model_cpu_offload'):
            pipe.enable_model_cpu_offload()
            logger.info("CPU offloading enabled")

        models[model_type] = pipe
        logger.info(f"{model_type} model loaded successfully!")
        return pipe

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        traceback.print_exc()
        raise

def process_image(image_base64: str) -> Any:
    """Convert base64 image to PIL Image"""
    from PIL import Image
    import io

    image_bytes = base64.b64decode(image_base64)
    image = Image.open(io.BytesIO(image_bytes))
    return image

def process_images(images_base64: list) -> list:
    """Convert list of base64 images to list of PIL Images"""
    return [process_image(img_b64) for img_b64 in images_base64]

def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main handler function for RunPod serverless worker

    Args:
        job: RunPod job dictionary containing:
            - input: Dict with generation parameters
                - prompt: Text prompt for generation (required for text-to-3D)
                - image: Base64 encoded single image (optional, for single-view)
                - images: Array of base64 encoded images (optional, for multi-view)
                - model_type: "standard", "mini", or "mv" (auto-selected if not specified)
                - num_steps: Number of inference steps (default: 30)
                - guidance_scale: Guidance scale value (default: 7.5)
                - seed: Random seed (-1 for random)
                - texture: Enable texture generation (default: True)
                - output_format: Output format - glb, obj, etc. (default: glb)

    Returns:
        Dict containing status and results

    Notes:
        - If 'images' array is provided, multi-view model (mv) will be used
        - If single 'image' is provided, standard model will be used
        - If no images, text-to-3D with standard model will be used
        - model_type can be explicitly set to override auto-selection
    """
    job_input = job.get("input", {})

    try:
        # Parse input parameters
        prompt = job_input.get("prompt", "")
        image_base64 = job_input.get("image", None)
        images_base64 = job_input.get("images", None)
        model_type = job_input.get("model_type", None)  # Auto-select if not provided
        num_steps = job_input.get("num_steps", 30)
        guidance_scale = job_input.get("guidance_scale", 7.5)
        seed = job_input.get("seed", -1)
        texture_enabled = job_input.get("texture", True)
        output_format = job_input.get("output_format", "glb")

        # Process images and auto-select model type
        images = None
        image = None

        if images_base64 and len(images_base64) > 1:
            # Multi-view mode
            images = process_images(images_base64)
            if not model_type:
                model_type = "mv"  # Auto-select multi-view model
            logger.info(f"Processing {len(images)} images for multi-view generation")
        elif images_base64 and len(images_base64) == 1:
            # Single image from array
            image = process_image(images_base64[0])
            if not model_type:
                model_type = "standard"
            logger.info(f"Processing single image from array: {image.size}")
        elif image_base64:
            # Single image (legacy parameter)
            image = process_image(image_base64)
            if not model_type:
                model_type = "standard"
            logger.info(f"Processing single image: {image.size}")
        else:
            # Text-to-3D mode
            if not model_type:
                model_type = "standard"
            logger.info(f"Text-to-3D mode with prompt: {prompt[:50]}...")

        logger.info(f"Using model: {model_type}")

        # Set random seed
        if seed == -1:
            import random
            seed = random.randint(0, 2**32 - 1)

        generator = torch.Generator("cuda").manual_seed(seed)
        logger.info(f"Using seed: {seed}")

        # Load model
        model = get_model(model_type)

        # Generate 3D model
        logger.info(f"Starting 3D generation...")

        with torch.cuda.amp.autocast():
            if images:
                # Multi-view image-to-3D generation
                result = model(
                    images=images,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=generator
                )
            elif image:
                # Single image-to-3D generation
                result = model(
                    image=image,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=generator
                )
            else:
                # Text-to-3D generation
                result = model(
                    prompt=prompt,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=generator
                )

        logger.info("3D generation complete!")

        # Process the output
        output_path = f"/tmp/output.{output_format}"

        # Save the 3D model (adapt based on actual Hunyuan3D output)
        if hasattr(result, 'save'):
            result.save(output_path)
        elif hasattr(result, 'meshes'):
            import trimesh
            mesh = result.meshes[0]
            mesh.export(output_path)
        else:
            # Fallback: save raw result
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(result, f)

        # Read and encode output
        with open(output_path, 'rb') as f:
            output_data = base64.b64encode(f.read()).decode('utf-8')

        # Clean up
        os.remove(output_path)
        torch.cuda.empty_cache()

        return {
            "status": "success",
            "output": output_data,
            "format": output_format,
            "seed": seed,
            "message": "3D model generated successfully",
            "metadata": {
                "model_type": model_type,
                "num_steps": num_steps,
                "guidance_scale": guidance_scale
            }
        }

    except Exception as e:
        logger.error(f"Error in handler: {e}")
        traceback.print_exc()
        return {
            "status": "error",
            "message": str(e),
            "traceback": traceback.format_exc()
        }

# Optional: Preload model if PRELOAD_MODEL env var is set
# This is disabled by default for slim images where models are downloaded on-demand
if os.getenv("PRELOAD_MODEL", "false").lower() == "true":
    model_to_preload = os.getenv("PRELOAD_MODEL_TYPE", "standard")
    logger.info(f"Preloading {model_to_preload} model...")
    try:
        get_model(model_to_preload)
        logger.info(f"{model_to_preload} model preloaded successfully!")
    except Exception as e:
        logger.warning(f"Could not preload model: {e}")
else:
    logger.info("Model preloading disabled. Models will be downloaded on first use.")
    logger.info("Set PRELOAD_MODEL=true environment variable to enable preloading.")

# Start the RunPod handler
logger.info("Starting RunPod serverless handler...")
runpod.serverless.start({"handler": handler})
