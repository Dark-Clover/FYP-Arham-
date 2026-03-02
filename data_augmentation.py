"""
Data Augmentation Script for CropCare Maize Dataset
Applies various augmentations to increase dataset diversity for better model training
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

class DataAugmenter:
    def __init__(self, output_dir="augmented_dataset"):
        """
        Initialize the data augmenter with augmentation pipeline
        
        Args:
            output_dir: Directory to save augmented images
        """
        self.output_dir = output_dir
        
        # Define augmentation pipeline
        # This includes rotations, flips, brightness, contrast, etc.
        self.augmentation_pipeline = A.Compose([
            # Geometric transformations
            A.Rotate(limit=45, p=0.7),  # Rotate up to 45 degrees
            A.HorizontalFlip(p=0.5),   # Horizontal flip
            A.VerticalFlip(p=0.3),      # Vertical flip
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=30,
                p=0.7
            ),
            
            # Color transformations
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.7
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.6
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            
            # Noise and blur
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.4),
            A.GaussianBlur(blur_limit=(3, 7), p=0.4),
            
            # Weather effects (simulating different lighting conditions)
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), p=0.3),
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), p=0.2),
            
            # Crop and resize
            A.RandomResizedCrop(
                height=640,
                width=640,
                scale=(0.8, 1.0),
                p=0.5
            ),
            
            # Normalize
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Light augmentation for validation (only geometric transforms)
        self.light_augmentation = A.Compose([
            A.Resize(640, 640),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def augment_image(self, image_path, output_path, num_augmentations=3):
        """
        Augment a single image and save multiple versions
        
        Args:
            image_path: Path to input image
            output_path: Base path for output (without extension)
            num_augmentations: Number of augmented versions to create
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not read image {image_path}")
            return
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Save original (resized and normalized)
        original = self.light_augmentation(image=image)['image']
        original_denorm = self.denormalize(original)
        cv2.imwrite(f"{output_path}_original.jpg", 
                   cv2.cvtColor(original_denorm, cv2.COLOR_RGB2BGR))
        
        # Create augmented versions
        for i in range(num_augmentations):
            augmented = self.augmentation_pipeline(image=image)['image']
            augmented_denorm = self.denormalize(augmented)
            cv2.imwrite(f"{output_path}_aug_{i+1}.jpg",
                       cv2.cvtColor(augmented_denorm, cv2.COLOR_RGB2BGR))
    
    def denormalize(self, image):
        """Denormalize image for saving"""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = image * std + mean
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
        return image
    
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
            # Create output filename
            relative_path = img_file.relative_to(input_path)
            output_file = output_path / relative_path.parent / relative_path.stem
            
            # Create parent directory if needed
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Augment image
            self.augment_image(img_file, str(output_file), num_augmentations)
    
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
