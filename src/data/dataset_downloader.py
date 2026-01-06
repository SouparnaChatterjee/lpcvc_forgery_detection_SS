# save as: src/data/dataset_downloader.py
# REPLACE the entire contents of this file

import os
import shutil
from pathlib import Path
from typing import Optional, Tuple
import random
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from tqdm import tqdm


class DatasetManager:
    """Manages dataset downloading and preparation."""
    
    def __init__(self, data_root: str = "data"):
        self.data_root = Path(data_root)
        self.data_root.mkdir(exist_ok=True)
        
    def prepare_dataset(
        self,
        dataset_name: str = "synthetic",
        train_size: int = 2000,
        val_size: int = 400,
        test_size: int = 400
    ) -> Tuple[Path, Path, Path]:
        """
        Prepare dataset for training.
        
        For LPCVC, we'll use a synthetic dataset that simulates
        common forgery patterns. This ensures:
        1. No licensing issues
        2. Controlled difficulty
        3. Known ground truth
        """
        
        if dataset_name == "synthetic":
            return self._create_synthetic_dataset(
                train_size, val_size, test_size
            )
        else:
            raise ValueError(f"Dataset {dataset_name} not implemented")
    
    def _create_synthetic_dataset(
        self,
        train_size: int,
        val_size: int,
        test_size: int
    ) -> Tuple[Path, Path, Path]:
        """Create a synthetic forgery detection dataset."""
        
        print("\n" + "=" * 60)
        print("Creating Synthetic Forgery Dataset")
        print("=" * 60)
        
        # Create directories
        train_dir = self.data_root / "forgery_dataset" / "train"
        val_dir = self.data_root / "forgery_dataset" / "val"
        test_dir = self.data_root / "forgery_dataset" / "test"
        
        for split_dir in [train_dir, val_dir, test_dir]:
            (split_dir / "real").mkdir(parents=True, exist_ok=True)
            (split_dir / "forged").mkdir(parents=True, exist_ok=True)
        
        # Generate images
        generator = SyntheticForgeryGenerator()
        
        splits = [
            ("train", train_dir, train_size),
            ("val", val_dir, val_size),
            ("test", test_dir, test_size)
        ]
        
        for split_name, split_dir, size in splits:
            print(f"\nGenerating {split_name} set ({size} images)...")
            
            # Half real, half forged
            real_count = size // 2
            forged_count = size - real_count
            
            # Generate real images
            print(f"  Creating {real_count} authentic images...")
            for i in tqdm(range(real_count), desc="  Real"):
                img = generator.create_authentic_image()
                img.save(split_dir / "real" / f"real_{i:05d}.png")
            
            # Generate forged images
            print(f"  Creating {forged_count} forged images...")
            for i in tqdm(range(forged_count), desc="  Forged"):
                img = generator.create_forged_image()
                img.save(split_dir / "forged" / f"forged_{i:05d}.png")
        
        print("\n✓ Dataset created successfully!")
        print(f"  Train: {train_dir}")
        print(f"  Val: {val_dir}")
        print(f"  Test: {test_dir}")
        
        return train_dir, val_dir, test_dir


class SyntheticForgeryGenerator:
    """
    Generates synthetic images for forgery detection training.
    
    Creates realistic variations of:
    - Authentic images: Natural scenes with consistent properties
    - Forged images: Images with detectable manipulation artifacts
    """
    
    def __init__(self, image_size: Tuple[int, int] = (256, 256)):
        self.image_size = image_size
        
        # Forgery types with weights
        self.forgery_types = [
            ("splice", 0.3),
            ("copy_move", 0.25),
            ("blur_inconsistent", 0.15),
            ("noise_inconsistent", 0.15),
            ("jpeg_artifact", 0.15)
        ]
    
    def create_authentic_image(self) -> Image.Image:
        """Create an authentic-looking synthetic image."""
        scene_type = random.choice([
            "gradient", "texture", "geometric", "natural"
        ])
        
        if scene_type == "gradient":
            img = self._create_gradient_scene()
        elif scene_type == "texture":
            img = self._create_texture_scene()
        elif scene_type == "geometric":
            img = self._create_geometric_scene()
        else:
            img = self._create_natural_scene()
        
        img = self._apply_consistent_processing(img)
        return img
    
    def create_forged_image(self) -> Image.Image:
        """Create a forged image with detectable artifacts."""
        base_img = self.create_authentic_image()
        forgery_type = self._select_forgery_type()
        
        if forgery_type == "splice":
            return self._apply_splice_forgery(base_img)
        elif forgery_type == "copy_move":
            return self._apply_copy_move_forgery(base_img)
        elif forgery_type == "blur_inconsistent":
            return self._apply_blur_inconsistency(base_img)
        elif forgery_type == "noise_inconsistent":
            return self._apply_noise_inconsistency(base_img)
        else:
            return self._apply_jpeg_artifacts(base_img)
    
    def _select_forgery_type(self) -> str:
        """Select forgery type based on weights."""
        types, weights = zip(*self.forgery_types)
        return random.choices(types, weights=weights)[0]
    
    def _create_gradient_scene(self) -> Image.Image:
        """Create a gradient-based scene."""
        img = Image.new('RGB', self.image_size)
        pixels = img.load()
        
        c1 = tuple(random.randint(30, 225) for _ in range(3))
        c2 = tuple(random.randint(30, 225) for _ in range(3))
        horizontal = random.random() > 0.5
        
        for y in range(self.image_size[1]):
            for x in range(self.image_size[0]):
                if horizontal:
                    t = x / self.image_size[0]
                else:
                    t = y / self.image_size[1]
                
                color = tuple(int(c1[i] + t * (c2[i] - c1[i])) for i in range(3))
                pixels[x, y] = color
        
        return img
    
    def _create_texture_scene(self) -> Image.Image:
        """Create a texture-based scene."""
        noise = np.random.randint(0, 256, (*self.image_size[::-1], 3), dtype=np.uint8)
        img = Image.fromarray(noise)
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(2, 5)))
        
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(random.uniform(0.5, 1.5))
        
        return img
    
    def _create_geometric_scene(self) -> Image.Image:
        """Create a geometric scene with shapes."""
        from PIL import ImageDraw
        
        bg_color = tuple(random.randint(180, 240) for _ in range(3))
        img = Image.new('RGB', self.image_size, bg_color)
        draw = ImageDraw.Draw(img)
        
        num_shapes = random.randint(5, 15)
        for _ in range(num_shapes):
            shape_type = random.choice(["rect", "ellipse", "polygon"])
            color = tuple(random.randint(20, 200) for _ in range(3))
            
            x1 = random.randint(0, self.image_size[0] - 50)
            y1 = random.randint(0, self.image_size[1] - 50)
            x2 = x1 + random.randint(20, 100)
            y2 = y1 + random.randint(20, 100)
            
            if shape_type == "rect":
                draw.rectangle([x1, y1, x2, y2], fill=color)
            elif shape_type == "ellipse":
                draw.ellipse([x1, y1, x2, y2], fill=color)
            else:
                points = [(random.randint(x1, x2), random.randint(y1, y2)) 
                         for _ in range(random.randint(3, 6))]
                if len(points) >= 3:
                    draw.polygon(points, fill=color)
        
        return img
    
    def _create_natural_scene(self) -> Image.Image:
        """Create a natural-looking scene with multiple elements."""
        img = self._create_gradient_scene()
        
        from PIL import ImageDraw
        draw_img = img.copy()
        draw = ImageDraw.Draw(draw_img)
        
        ground_y = random.randint(self.image_size[1]//2, self.image_size[1]*3//4)
        ground_color = tuple(random.randint(50, 150) for _ in range(3))
        draw.rectangle(
            [0, ground_y, self.image_size[0], self.image_size[1]],
            fill=ground_color
        )
        
        img = Image.blend(img, draw_img, 0.7)
        return img
    
    def _apply_consistent_processing(self, img: Image.Image) -> Image.Image:
        """Apply consistent post-processing to authentic images."""
        if random.random() > 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
        
        if random.random() > 0.5:
            img_array = np.array(img)
            noise = np.random.normal(0, random.uniform(2, 5), img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_array)
        
        if random.random() > 0.5:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(random.uniform(0.9, 1.1))
        
        return img
    
    def _apply_splice_forgery(self, img: Image.Image) -> Image.Image:
        """Apply splicing forgery - insert foreign region."""
        img_array = np.array(img)
        h, w = img_array.shape[:2]
        
        rh = random.randint(h//6, h//3)
        rw = random.randint(w//6, w//3)
        ry = random.randint(0, h - rh)
        rx = random.randint(0, w - rw)
        
        splice_region = np.random.randint(0, 256, (rh, rw, 3), dtype=np.uint8)
        
        base_color = img_array[ry:ry+rh, rx:rx+rw].mean(axis=(0,1))
        color_shift = np.array([
            random.randint(-50, 50),
            random.randint(-50, 50),
            random.randint(-50, 50)
        ])
        
        splice_region = np.clip(
            splice_region * 0.3 + (base_color + color_shift) * 0.7,
            0, 255
        ).astype(np.uint8)
        
        splice_img = Image.fromarray(splice_region)
        splice_img = splice_img.filter(
            ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0))
        )
        splice_region = np.array(splice_img)
        
        img_array[ry:ry+rh, rx:rx+rw] = splice_region
        return Image.fromarray(img_array)
    
    def _apply_copy_move_forgery(self, img: Image.Image) -> Image.Image:
        """Apply copy-move forgery - duplicate a region."""
        img_array = np.array(img)
        h, w = img_array.shape[:2]
        
        rh = random.randint(h//6, h//4)
        rw = random.randint(w//6, w//4)
        sy = random.randint(0, h - rh)
        sx = random.randint(0, w - rw)
        
        copied = img_array[sy:sy+rh, sx:sx+rw].copy()
        
        # Find non-overlapping destination
        max_attempts = 10
        for _ in range(max_attempts):
            dy = random.randint(0, h - rh)
            dx = random.randint(0, w - rw)
            if abs(dy - sy) >= rh or abs(dx - sx) >= rw:
                break
        
        if random.random() > 0.5:
            copied_img = Image.fromarray(copied)
            angle = random.choice([90, 180, 270])
            copied_img = copied_img.rotate(angle, expand=False)
            copied = np.array(copied_img)
            # Ensure size matches after rotation
            copied = copied[:rh, :rw]
        
        img_array[dy:dy+rh, dx:dx+rw] = copied
        return Image.fromarray(img_array)
    
    def _apply_blur_inconsistency(self, img: Image.Image) -> Image.Image:
        """Apply inconsistent blur to a region."""
        blurred = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(3, 6)))
        
        mask = Image.new('L', img.size, 0)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(mask)
        
        x1 = random.randint(0, img.size[0]//2)
        y1 = random.randint(0, img.size[1]//2)
        x2 = x1 + random.randint(img.size[0]//4, img.size[0]//2)
        y2 = y1 + random.randint(img.size[1]//4, img.size[1]//2)
        
        draw.ellipse([x1, y1, x2, y2], fill=255)
        
        if random.random() > 0.5:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=2))
        
        return Image.composite(blurred, img, mask)
    
    def _apply_noise_inconsistency(self, img: Image.Image) -> Image.Image:
        """Apply inconsistent noise to a region."""
        img_array = np.array(img)
        h, w = img_array.shape[:2]
        
        rh = random.randint(h//4, h//2)
        rw = random.randint(w//4, w//2)
        ry = random.randint(0, h - rh)
        rx = random.randint(0, w - rw)
        
        noise_level = random.uniform(15, 40)
        noise = np.random.normal(0, noise_level, (rh, rw, 3))
        
        img_array[ry:ry+rh, rx:rx+rw] = np.clip(
            img_array[ry:ry+rh, rx:rx+rw] + noise,
            0, 255
        ).astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    def _apply_jpeg_artifacts(self, img: Image.Image) -> Image.Image:
        """Apply double JPEG compression artifacts."""
        import io
        
        buffer1 = io.BytesIO()
        img.save(buffer1, format='JPEG', quality=random.randint(70, 90))
        buffer1.seek(0)
        img1 = Image.open(buffer1).copy()
        buffer1.close()
        
        buffer2 = io.BytesIO()
        img1.save(buffer2, format='JPEG', quality=random.randint(50, 75))
        buffer2.seek(0)
        img2 = Image.open(buffer2).copy()
        buffer2.close()
        
        return img2.convert('RGB')


def create_dataset():
    """Convenience function to create the dataset."""
    manager = DatasetManager()
    return manager.prepare_dataset(
        dataset_name="synthetic",
        train_size=2000,
        val_size=400,
        test_size=400
    )


if __name__ == "__main__":
    create_dataset()