# save as: src/utils/create_sample_data.py

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
from pathlib import Path
import random

def create_sample_images(
    output_dir: str = "data/sample",
    num_real: int = 10,
    num_forged: int = 10,
    image_size: tuple = (224, 224)
):
    """
    Create synthetic sample images for testing.
    
    Real images: Clean synthetic patterns
    Forged images: Images with artifacts (blur, noise, edge artifacts)
    """
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "real"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "forged"), exist_ok=True)
    
    print("Creating sample images...")
    
    # Create "real" images (clean)
    for i in range(num_real):
        # Create clean image with natural-looking patterns
        img = create_clean_image(image_size)
        img.save(os.path.join(output_dir, "real", f"real_{i:04d}.png"))
    
    print(f"  Created {num_real} 'real' images")
    
    # Create "forged" images (with artifacts)
    for i in range(num_forged):
        # Create image with forgery artifacts
        img = create_forged_image(image_size)
        img.save(os.path.join(output_dir, "forged", f"forged_{i:04d}.png"))
    
    print(f"  Created {num_forged} 'forged' images")
    print(f"  Output directory: {output_dir}")


def create_clean_image(size: tuple) -> Image.Image:
    """Create a clean synthetic image."""
    # Random base color
    base_color = (
        random.randint(50, 200),
        random.randint(50, 200),
        random.randint(50, 200)
    )
    
    img = Image.new('RGB', size, base_color)
    draw = ImageDraw.Draw(img)
    
    # Add some natural-looking elements
    for _ in range(random.randint(3, 8)):
        x1 = random.randint(0, size[0])
        y1 = random.randint(0, size[1])
        x2 = x1 + random.randint(20, 80)
        y2 = y1 + random.randint(20, 80)
        
        color = (
            base_color[0] + random.randint(-30, 30),
            base_color[1] + random.randint(-30, 30),
            base_color[2] + random.randint(-30, 30)
        )
        color = tuple(max(0, min(255, c)) for c in color)
        
        if random.random() > 0.5:
            draw.ellipse([x1, y1, x2, y2], fill=color)
        else:
            draw.rectangle([x1, y1, x2, y2], fill=color)
    
    # Slight blur for natural look
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    return img


def create_forged_image(size: tuple) -> Image.Image:
    """Create an image with forgery artifacts."""
    # Start with a clean base
    img = create_clean_image(size)
    
    # Apply forgery artifacts
    artifact_type = random.choice(['splice', 'blur_region', 'noise', 'edge'])
    
    if artifact_type == 'splice':
        # Add a spliced region with different characteristics
        img = add_splice_artifact(img)
    elif artifact_type == 'blur_region':
        # Add inconsistent blur
        img = add_blur_artifact(img)
    elif artifact_type == 'noise':
        # Add inconsistent noise
        img = add_noise_artifact(img)
    else:
        # Add edge artifacts
        img = add_edge_artifact(img)
    
    return img


def add_splice_artifact(img: Image.Image) -> Image.Image:
    """Add a spliced region with different lighting/color."""
    draw = ImageDraw.Draw(img)
    
    size = img.size
    x1 = random.randint(size[0]//4, size[0]//2)
    y1 = random.randint(size[1]//4, size[1]//2)
    x2 = x1 + random.randint(40, 80)
    y2 = y1 + random.randint(40, 80)
    
    # Different color temperature
    splice_color = (
        random.randint(100, 255),
        random.randint(50, 150),
        random.randint(50, 150)
    )
    
    draw.rectangle([x1, y1, x2, y2], fill=splice_color)
    
    return img


def add_blur_artifact(img: Image.Image) -> Image.Image:
    """Add inconsistent blur to a region."""
    # Create a heavily blurred version
    blurred = img.filter(ImageFilter.GaussianBlur(radius=3))
    
    # Create mask for blurred region
    mask = Image.new('L', img.size, 0)
    draw = ImageDraw.Draw(mask)
    
    size = img.size
    x1 = random.randint(0, size[0]//2)
    y1 = random.randint(0, size[1]//2)
    x2 = x1 + random.randint(60, 120)
    y2 = y1 + random.randint(60, 120)
    
    draw.ellipse([x1, y1, x2, y2], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
    
    # Composite
    return Image.composite(blurred, img, mask)


def add_noise_artifact(img: Image.Image) -> Image.Image:
    """Add inconsistent noise pattern."""
    img_array = np.array(img)
    
    # Create noise mask for a region
    size = img.size
    x1 = random.randint(0, size[0]//2)
    y1 = random.randint(0, size[1]//2)
    x2 = min(x1 + random.randint(60, 120), size[0])
    y2 = min(y1 + random.randint(60, 120), size[1])
    
    noise = np.random.normal(0, 25, (y2-y1, x2-x1, 3))
    img_array[y1:y2, x1:x2] = np.clip(
        img_array[y1:y2, x1:x2] + noise, 0, 255
    ).astype(np.uint8)
    
    return Image.fromarray(img_array)


def add_edge_artifact(img: Image.Image) -> Image.Image:
    """Add edge artifacts (common in poor compositing)."""
    draw = ImageDraw.Draw(img)
    
    size = img.size
    x1 = random.randint(size[0]//4, size[0]//2)
    y1 = random.randint(size[1]//4, size[1]//2)
    x2 = x1 + random.randint(40, 80)
    y2 = y1 + random.randint(40, 80)
    
    # Draw harsh edge
    edge_color = (random.randint(0, 50), random.randint(0, 50), random.randint(0, 50))
    draw.rectangle([x1, y1, x2, y2], outline=edge_color, width=2)
    
    return img


if __name__ == "__main__":
    create_sample_images(
        output_dir="data/sample",
        num_real=20,
        num_forged=20
    )
    print("\nSample data created successfully!")