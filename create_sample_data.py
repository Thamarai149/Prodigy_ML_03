"""
Create sample synthetic data for testing the Cat vs Dog SVM classifier
This creates simple synthetic images to test the pipeline without needing the full dataset
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import random

def create_synthetic_cat(size=(128, 128)):
    """Create a synthetic cat-like image"""
    img = Image.new('L', size, color=200)  # Light gray background
    draw = ImageDraw.Draw(img)
    
    # Cat features - triangular ears, round face, whiskers
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # Face (circle)
    face_radius = min(size) // 4
    draw.ellipse([center_x - face_radius, center_y - face_radius,
                  center_x + face_radius, center_y + face_radius], 
                 fill=150, outline=100)
    
    # Ears (triangles)
    ear_size = face_radius // 2
    # Left ear
    draw.polygon([center_x - face_radius + 10, center_y - face_radius,
                  center_x - face_radius + 10 + ear_size, center_y - face_radius - ear_size,
                  center_x - face_radius + 10 + ear_size * 2, center_y - face_radius],
                 fill=120, outline=80)
    # Right ear
    draw.polygon([center_x + face_radius - 10, center_y - face_radius,
                  center_x + face_radius - 10 - ear_size, center_y - face_radius - ear_size,
                  center_x + face_radius - 10 - ear_size * 2, center_y - face_radius],
                 fill=120, outline=80)
    
    # Eyes
    eye_y = center_y - face_radius // 3
    draw.ellipse([center_x - face_radius // 2, eye_y - 5,
                  center_x - face_radius // 2 + 10, eye_y + 5], fill=50)
    draw.ellipse([center_x + face_radius // 2 - 10, eye_y - 5,
                  center_x + face_radius // 2, eye_y + 5], fill=50)
    
    # Nose (small triangle)
    nose_y = center_y
    draw.polygon([center_x, nose_y - 5,
                  center_x - 5, nose_y + 5,
                  center_x + 5, nose_y + 5], fill=80)
    
    # Add some noise
    pixels = np.array(img)
    noise = np.random.normal(0, 10, pixels.shape)
    pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(pixels)

def create_synthetic_dog(size=(128, 128)):
    """Create a synthetic dog-like image"""
    img = Image.new('L', size, color=180)  # Slightly darker background
    draw = ImageDraw.Draw(img)
    
    # Dog features - floppy ears, elongated snout
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # Face (oval)
    face_width = min(size) // 3
    face_height = min(size) // 2.5
    draw.ellipse([center_x - face_width, center_y - face_height,
                  center_x + face_width, center_y + face_height], 
                 fill=130, outline=90)
    
    # Ears (ovals - floppy)
    ear_width = face_width // 2
    ear_height = face_height // 1.5
    # Left ear
    draw.ellipse([center_x - face_width - ear_width // 2, center_y - face_height,
                  center_x - face_width + ear_width // 2, center_y - face_height + ear_height],
                 fill=110, outline=70)
    # Right ear
    draw.ellipse([center_x + face_width - ear_width // 2, center_y - face_height,
                  center_x + face_width + ear_width // 2, center_y - face_height + ear_height],
                 fill=110, outline=70)
    
    # Eyes
    eye_y = center_y - face_height // 2
    draw.ellipse([center_x - face_width // 2, eye_y - 5,
                  center_x - face_width // 2 + 10, eye_y + 5], fill=40)
    draw.ellipse([center_x + face_width // 2 - 10, eye_y - 5,
                  center_x + face_width // 2, eye_y + 5], fill=40)
    
    # Snout (elongated)
    snout_y = center_y + face_height // 3
    draw.ellipse([center_x - face_width // 3, snout_y - 15,
                  center_x + face_width // 3, snout_y + 15], fill=100, outline=60)
    
    # Nose
    draw.ellipse([center_x - 5, snout_y + 10,
                  center_x + 5, snout_y + 20], fill=60)
    
    # Add some noise
    pixels = np.array(img)
    noise = np.random.normal(0, 15, pixels.shape)
    pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(pixels)

def create_sample_dataset(num_samples=50):
    """
    Create a sample dataset with synthetic cat and dog images
    
    Args:
        num_samples: Number of samples per class
    """
    print(f"Creating sample dataset with {num_samples} cats and {num_samples} dogs...")
    
    # Create directories
    os.makedirs('data/train/cats', exist_ok=True)
    os.makedirs('data/train/dogs', exist_ok=True)
    
    # Generate cat images
    print("Generating cat images...")
    for i in range(num_samples):
        img = create_synthetic_cat()
        img.save(f'data/train/cats/cat_{i:03d}.png')
        if i % 10 == 0:
            print(f"Generated {i+1}/{num_samples} cats")
    
    # Generate dog images
    print("Generating dog images...")
    for i in range(num_samples):
        img = create_synthetic_dog()
        img.save(f'data/train/dogs/dog_{i:03d}.png')
        if i % 10 == 0:
            print(f"Generated {i+1}/{num_samples} dogs")
    
    print(f"\nSample dataset created successfully!")
    print(f"Total images: {num_samples * 2}")
    print("Directory structure:")
    print("data/")
    print("├── train/")
    print("│   ├── cats/ ({} images)".format(num_samples))
    print("│   └── dogs/ ({} images)".format(num_samples))

def main():
    """Main function"""
    print("="*60)
    print("Sample Data Generator for Cat vs Dog SVM")
    print("="*60)
    
    create_sample_dataset(num_samples=100)
    
    print("\nYou can now run the classifier:")
    print("python cat_dog_svm_simple.py")

if __name__ == "__main__":
    main()