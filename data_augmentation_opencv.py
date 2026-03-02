"""
Data Augmentation Script for CropCare Maize Dataset (OpenCV Version)
Uses OpenCV instead of albumentations to avoid numpy compatibility issues
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random

class DataAugmenter:
    def __init__(self, output_dir="augmented_dataset"):
        """
        Initialize the data augmenter with OpenCV-based augmentation
        
        Args:
            output_dir: Directory to save augmented images
        """
        self.output_dir = output_dir
    
    def rotate_image(self, image, angle):
        """Rotate image by angle degrees"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    
    def flip_image(self, image, flip_code):
        """Flip image: 0=vertical, 1=horizontal, -1=both"""
        return cv2.flip(image, flip_code)
    
    def adjust_brightness_contrast(self, image, brightness=0, contrast=1.0):
        """Adjust brightness and contrast"""
        if brightness != 0:
            image = cv2.convertScaleAbs(image, alpha=1, beta=brightness)
        if contrast != 1.0:
            image = cv2.convertScaleAbs(image, alpha=contrast, beta=0)
        return image
    
    def add_noise(self, image, noise_factor=25):
        """Add Gaussian noise"""
        noise = np.random.normal(0, noise_factor, image.shape).astype(np.uint8)
        noisy = cv2.add(image, noise)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def apply_blur(self, image, kernel_size=5):
        """Apply Gaussian blur"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def adjust_gamma(self, image, gamma=1.0):
        """Adjust gamma correction"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def augment_image(self, image):
        """Apply random augmentations to image"""
        augmented = image.copy()
        
        # Random rotation
        if random.random() < 0.7:
            angle = random.uniform(-45, 45)
            augmented = self.rotate_image(augmented, angle)
        
        # Random flip
        if random.random() < 0.5:
            augmented = self.flip_image(augmented, 1)  # Horizontal
        if random.random() < 0.3:
            augmented = self.flip_image(augmented, 0)  # Vertical
        
        # Brightness/Contrast adjustment
        if random.random() < 0.7:
            brightness = random.randint(-30, 30)
            contrast = random.uniform(0.7, 1.3)
            augmented = self.adjust_brightness_contrast(augmented, brightness, contrast)
        
        # Gamma correction
        if random.random() < 0.5:
            gamma = random.uniform(0.8, 1.2)
            augmented = self.adjust_gamma(augmented, gamma)
        
        # Add noise
        if random.random() < 0.4:
            noise_factor = random.randint(10, 30)
            augmented = self.add_noise(augmented, noise_factor)
        
        # Apply blur
        if random.random() < 0.4:
            kernel_size = random.choice([3, 5, 7])
            augmented = self.apply_blur(augmented, kernel_size)
        
        # Resize to standard size
        augmented = cv2.resize(augmented, (640, 640))
        
        return augmented
    
    def augment_directory(self, input_dir, output_subdir, num_augmentations=3):
        """
        Augment all images in a directory
        
        Args:
            input_dir: Input directory containing images
            output_subdir: Subdirectory name in output_dir
            num_augmentations: Number of augmented versions per image
        """
        input_path = Path(input_dir)
        output_path = Path(self.output_dir) / output_subdir
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        image_files = [f for f in input_path.rglob('*') 
                      if f.suffix in image_extensions]
        
        print(f"\nAugmenting {len(image_files)} images from {input_dir}")
        
        for img_file in tqdm(image_files, desc=f"Augmenting {output_subdir}"):
            # Read image
            image = cv2.imread(str(img_file))
            if image is None:
                print(f"Warning: Could not read image {img_file}")
                continue
            
            # Create output filename
            relative_path = img_file.relative_to(input_path)
            output_file = output_path / relative_path.parent / relative_path.stem
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Save original (resized)
            original_resized = cv2.resize(image, (640, 640))
            cv2.imwrite(f"{output_file}_original.jpg", original_resized)
            
            # Create augmented versions
            for i in range(num_augmentations):
                augmented = self.augment_image(image)
                cv2.imwrite(f"{output_file}_aug_{i+1}.jpg", augmented)
    
    def augment_dataset(self, disease_dir, nutrient_dir, num_augmentations=3):
        """
        Augment entire dataset
        
        Args:
            disease_dir: Directory containing disease subfolders
            nutrient_dir: Directory containing nutrient deficiency subfolders
            num_augmentations: Number of augmented versions per image
        """
        disease_path = Path(disease_dir)
        nutrient_path = Path(nutrient_dir)
        
        print("=" * 60)
        print("Starting Data Augmentation for CropCare Maize Dataset")
        print("=" * 60)
        
        # Augment disease images
        print("\n[1/2] Augmenting Disease Images...")
        for disease_folder in disease_path.iterdir():
            if disease_folder.is_dir():
                self.augment_directory(
                    disease_folder,
                    f"maizedisease/{disease_folder.name}",
                    num_augmentations
                )
        
        # Augment nutrient deficiency images
        print("\n[2/2] Augmenting Nutrient Deficiency Images...")
        for nutrient_folder in nutrient_path.iterdir():
            if nutrient_folder.is_dir():
                self.augment_directory(
                    nutrient_folder,
                    f"maizenutrient/{nutrient_folder.name}",
                    num_augmentations
                )
        
        print("\n" + "=" * 60)
        print("Data Augmentation Complete!")
        print(f"Augmented dataset saved to: {self.output_dir}")
        print("=" * 60)


def main():
    """Main function to run data augmentation"""
    # Paths to dataset folders
    # Try both possible locations
    base_dir = Path("Dataset/Dataset")
    if not base_dir.exists():
        base_dir = Path("Dataset")
    
    disease_dir = base_dir / "maizedisease"
    nutrient_dir = base_dir / "maizenutrient"
    
    # Check if directories exist
    if not disease_dir.exists():
        print(f"Error: Disease directory not found at {disease_dir}")
        return
    
    if not nutrient_dir.exists():
        print(f"Error: Nutrient directory not found at {nutrient_dir}")
        return
    
    # Create augmenter
    augmenter = DataAugmenter(output_dir="augmented_dataset")
    
    # Run augmentation (3 augmented versions per image)
    augmenter.augment_dataset(
        disease_dir=disease_dir,
        nutrient_dir=nutrient_dir,
        num_augmentations=3
    )


if __name__ == "__main__":
    main()
