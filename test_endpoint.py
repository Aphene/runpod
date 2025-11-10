#!/usr/bin/env python3
"""
Test script for Hunyuan3D-2 RunPod endpoint
"""

import os
import sys
import requests
import json
import base64
import time
from pathlib import Path
from typing import Optional, Dict, Any
from PIL import Image
import io

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

ENDPOINT_ID = os.getenv("RUNPOD_ENDPOINT_ID")
API_KEY = os.getenv("RUNPOD_API_KEY")

if not ENDPOINT_ID or not API_KEY:
    print("Error: Please set RUNPOD_ENDPOINT_ID and RUNPOD_API_KEY in .env")
    sys.exit(1)

def test_text_to_3d(
    prompt: str = "a cute robot dog, high quality, detailed",
    model_type: str = "standard",
    output_file: str = "output_text.glb"
) -> bool:
    """Test text-to-3D generation"""

    print(f"Testing text-to-3D generation...")
    print(f"Prompt: {prompt}")
    print(f"Model: {model_type}")

    url = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/runsync"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "input": {
            "prompt": prompt,
            "model_type": model_type,
            "num_steps": 30,
            "guidance_scale": 7.5,
            "texture": True,
            "output_format": "glb"
        }
    }

    print("Sending request...")
    start_time = time.time()

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=300)

        if response.status_code == 200:
            result = response.json()
            elapsed = time.time() - start_time

            if result.get("status") == "COMPLETED":
                output = result.get("output", {})
                if output.get("status") == "success":
                    # Save the 3D model
                    model_data = base64.b64decode(output["output"])
                    with open(output_file, "wb") as f:
                        f.write(model_data)
                    print(f"✓ Success! Model saved as {output_file}")
                    print(f"  Time: {elapsed:.2f} seconds")
                    print(f"  Seed: {output.get('seed')}")
                    return True
                else:
                    print(f"✗ Generation failed: {output.get('message')}")
            else:
                print(f"✗ Job failed: {result.get('status')}")
        else:
            print(f"✗ Request failed: {response.status_code}")
            print(response.text)

    except requests.Timeout:
        print("✗ Request timed out after 5 minutes")
    except Exception as e:
        print(f"✗ Error: {e}")

    return False

def test_image_to_3d(
    image_path: str = "test_image.jpg",
    model_type: str = "standard",
    output_file: str = "output_image.glb"
) -> bool:
    """Test image-to-3D generation"""

    if not Path(image_path).exists():
        print(f"Image file not found: {image_path}")
        return False

    print(f"Testing image-to-3D generation...")
    print(f"Image: {image_path}")
    print(f"Model: {model_type}")

    # Load and encode image
    with Image.open(image_path) as img:
        # Resize if too large
        if img.width > 1024 or img.height > 1024:
            img.thumbnail((1024, 1024))

        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

    url = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/runsync"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "input": {
            "image": img_base64,
            "model_type": model_type,
            "texture": True,
            "output_format": "glb"
        }
    }

    print("Sending request...")
    start_time = time.time()

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=300)

        if response.status_code == 200:
            result = response.json()
            elapsed = time.time() - start_time

            if result.get("status") == "COMPLETED":
                output = result.get("output", {})
                if output.get("status") == "success":
                    model_data = base64.b64decode(output["output"])
                    with open(output_file, "wb") as f:
                        f.write(model_data)
                    print(f"✓ Success! Model saved as {output_file}")
                    print(f"  Time: {elapsed:.2f} seconds")
                    return True

    except Exception as e:
        print(f"✗ Error: {e}")

    return False

def test_multiview_to_3d(
    image_paths: list = ["test_image1.jpg", "test_image2.jpg", "test_image3.jpg"],
    output_file: str = "output_multiview.glb"
) -> bool:
    """Test multi-view image-to-3D generation"""

    # Check if all images exist
    missing_images = [p for p in image_paths if not Path(p).exists()]
    if missing_images:
        print(f"Image files not found: {missing_images}")
        return False

    print(f"Testing multi-view image-to-3D generation...")
    print(f"Images: {len(image_paths)} views")

    # Load and encode all images
    images_base64 = []
    for image_path in image_paths:
        with Image.open(image_path) as img:
            # Resize if too large
            if img.width > 1024 or img.height > 1024:
                img.thumbnail((1024, 1024))

            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode()
            images_base64.append(img_b64)

    url = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/runsync"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "input": {
            "images": images_base64,  # Array of images
            # model_type will auto-select to "mv"
            "texture": True,
            "output_format": "glb"
        }
    }

    print("Sending request...")
    print("Note: First use of MV model may take 5-10 minutes to download...")
    start_time = time.time()

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=900)  # 15 min timeout

        if response.status_code == 200:
            result = response.json()
            elapsed = time.time() - start_time

            if result.get("status") == "COMPLETED":
                output = result.get("output", {})
                if output.get("status") == "success":
                    model_data = base64.b64decode(output["output"])
                    with open(output_file, "wb") as f:
                        f.write(model_data)
                    print(f"✓ Success! Model saved as {output_file}")
                    print(f"  Time: {elapsed:.2f} seconds")
                    return True
                else:
                    print(f"✗ Generation failed: {output.get('message')}")
            else:
                print(f"✗ Job failed: {result.get('status')}")
        else:
            print(f"✗ Request failed: {response.status_code}")
            print(response.text)

    except requests.Timeout:
        print("✗ Request timed out after 15 minutes")
    except Exception as e:
        print(f"✗ Error: {e}")

    return False

def test_endpoint_health() -> bool:
    """Check if endpoint is healthy"""

    print("Checking endpoint health...")

    url = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/health"

    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Endpoint is healthy")
            print(f"  Workers: {data.get('workers', {}).get('running', 0)} running")
            return True
    except Exception as e:
        print(f"✗ Health check failed: {e}")

    return False

def main():
    """Run all tests"""

    print("="*60)
    print("Hunyuan3D-2 RunPod Endpoint Test Suite")
    print("="*60)
    print()

    # Check endpoint health
    if not test_endpoint_health():
        print("\nEndpoint is not healthy. Please check your deployment.")
        return

    print()

    # Test text-to-3D
    test_text_to_3d(
        prompt="a futuristic robot cat with glowing eyes",
        model_type="standard"
    )

    print()

    # Test with mini model (faster, less VRAM)
    test_text_to_3d(
        prompt="a simple wooden chair",
        model_type="mini",
        output_file="output_mini.glb"
    )

    print()

    # Test image-to-3D if test image exists
    if Path("test_image.jpg").exists():
        test_image_to_3d()
    else:
        print("Skipping image-to-3D test (no test_image.jpg found)")

    print()

    # Test multi-view if test images exist
    multiview_images = ["test_image1.jpg", "test_image2.jpg", "test_image3.jpg"]
    if all(Path(img).exists() for img in multiview_images):
        print("Testing multi-view generation...")
        test_multiview_to_3d(multiview_images)
    else:
        print("Skipping multi-view test (test_image1.jpg, test_image2.jpg, test_image3.jpg not found)")

    print()
    print("="*60)
    print("Testing complete!")
    print("="*60)

if __name__ == "__main__":
    main()
