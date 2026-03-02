"""
Dataset Preparation Script for YOLO Format
Converts augmented images to YOLO segmentation format with bounding boxes and masks
"""

import os
import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm
import yaml
from sklearn.model_selection import train_test_split

class DatasetPreparer:
    def __init__(self, augmented_dir="augmented_dataset", output_dir="yolo_dataset"):
        """
        Initialize dataset preparer
        
        Args:
            augmented_dir: Directory containing augmented images
            output_dir: Output directory for YOLO format dataset
        """
        self.augmented_dir = Path(augmented_dir)
        self.output_dir = Path(output_dir)
        
        # Create YOLO directory structure
        self.train_images_dir = self.output_dir / "train" / "images"
        self.train_labels_dir = self.output_dir / "train" / "labels"
        self.val_images_dir = self.output_dir / "val" / "images"
        self.val_labels_dir = self.output_dir / "val" / "labels"
        
        # Create directories
        for dir_path in [self.train_images_dir, self.train_labels_dir, 
                        self.val_images_dir, self.val_labels_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Class mapping
        self.classes = []
        self.class_to_id = {}
        self.id_to_class = {}
    
    def create_bounding_box(self, image_shape):
        """
        Create a bounding box covering the entire image
        For segmentation, we'll use the full image as the object
        
        Args:
            image_shape: (height, width) of the image
            
        Returns:
            Normalized bounding box coordinates [x_center, y_center, width, height]
        """
        height, width = image_shape[:2]
        # Full image bounding box (normalized)
        x_center = 0.5
        y_center = 0.5
        bbox_width = 1.0
        bbox_height = 1.0
        
        return [x_center, y_center, bbox_width, bbox_height]
    
    def create_segmentation_mask(self, image_shape):
        """
        Create a segmentation mask covering the entire image
        This creates a polygon that covers the full image
        
        Args:
            image_shape: (height, width) of the image
            
        Returns:
            Normalized polygon coordinates as list of points
        """
        height, width = image_shape[:2]
        
        # Create polygon covering entire image (normalized coordinates)
        # Format: [x1, y1, x2, y2, x3, y3, x4, y4]
        polygon = [
            0.0, 0.0,      # Top-left
            1.0, 0.0,      # Top-right
            1.0, 1.0,      # Bottom-right
            0.0, 1.0,      # Bottom-left
        ]
        
        return polygon
    
    def create_yolo_annotation(self, image_path, class_id):
        """
        Create YOLO format annotation file
        
        Args:
            image_path: Path to image file
            class_id: Class ID for this image
            
        Returns:
            Annotation string in YOLO format
        """
        # Read image to get dimensions
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # Create bounding box (full image)
        bbox = self.create_bounding_box(image.shape)
        
        # Create segmentation polygon (full image)
        polygon = self.create_segmentation_mask(image.shape)
        
        # YOLO format: class_id x_center y_center width height x1 y1 x2 y2 ... (segmentation)
        annotation = f"{class_id} {' '.join(map(str, bbox))} {' '.join(map(str, polygon))}"
        
        return annotation
    
    def process_category(self, category_path, category_name, class_id, split_ratio=0.2):
        """
        Process all images in a category folder
        
        Args:
            category_path: Path to category folder
            category_name: Name of the category
            class_id: Class ID for this category
            split_ratio: Ratio for validation split
        """
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        image_files = [f for f in category_path.rglob('*') 
                      if f.suffix in image_extensions]
        
        if len(image_files) == 0:
            print(f"Warning: No images found in {category_path}")
            return
        
        # Split into train and validation
        train_files, val_files = train_test_split(
            image_files, 
            test_size=split_ratio, 
            random_state=42
        )
        
        # Process training images
        for img_file in tqdm(train_files, desc=f"Processing {category_name} (train)"):
            # Copy image
            dest_img = self.train_images_dir / f"{category_name}_{img_file.name}"
            shutil.copy2(img_file, dest_img)
            
            # Create annotation
            annotation = self.create_yolo_annotation(img_file, class_id)
            if annotation:
                label_file = self.train_labels_dir / f"{category_name}_{img_file.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write(annotation)
        
        # Process validation images
        for img_file in tqdm(val_files, desc=f"Processing {category_name} (val)"):
            # Copy image
            dest_img = self.val_images_dir / f"{category_name}_{img_file.name}"
            shutil.copy2(img_file, dest_img)
            
            # Create annotation
            annotation = self.create_yolo_annotation(img_file, class_id)
            if annotation:
                label_file = self.val_labels_dir / f"{category_name}_{img_file.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write(annotation)
    
    def prepare_dataset(self, augmented_dir=None):
        """
        Prepare entire dataset in YOLO format
        
        Args:
            augmented_dir: Directory containing augmented images (optional)
        """
        if augmented_dir:
            self.augmented_dir = Path(augmented_dir)
        
        print("=" * 60)
        print("Preparing Dataset for YOLO Format")
        print("=" * 60)
        
        # Collect all categories
        disease_dir = self.augmented_dir / "maizedisease"
        nutrient_dir = self.augmented_dir / "maizenutrient"
        
        categories = {}
        class_id = 0
        
        # Process disease categories
        if disease_dir.exists():
            for disease_folder in sorted(disease_dir.iterdir()):
                if disease_folder.is_dir():
                    category_name = disease_folder.name
                    categories[category_name] = {
                        'path': disease_folder,
                        'type': 'disease',
                        'class_id': class_id
                    }
                    self.classes.append(category_name)
                    self.class_to_id[category_name] = class_id
                    self.id_to_class[class_id] = category_name
                    class_id += 1
        
        # Process nutrient deficiency categories
        if nutrient_dir.exists():
            for nutrient_folder in sorted(nutrient_dir.iterdir()):
                if nutrient_folder.is_dir():
                    category_name = nutrient_folder.name
                    categories[category_name] = {
                        'path': nutrient_folder,
                        'type': 'nutrient',
                        'class_id': class_id
                    }
                    self.classes.append(category_name)
                    self.class_to_id[category_name] = class_id
                    self.id_to_class[class_id] = category_name
                    class_id += 1
        
        print(f"\nFound {len(categories)} categories:")
        for cat_name, cat_info in categories.items():
            print(f"  - {cat_name} (Class {cat_info['class_id']}, Type: {cat_info['type']})")
        
        # Process each category
        print("\nProcessing categories...")
        for category_name, category_info in categories.items():
            self.process_category(
                category_info['path'],
                category_name,
                category_info['class_id']
            )
        
        # Create dataset.yaml file
        self.create_dataset_yaml()
        
        print("\n" + "=" * 60)
        print("Dataset Preparation Complete!")
        print(f"YOLO dataset saved to: {self.output_dir}")
        print("=" * 60)
    
    def create_dataset_yaml(self):
        """Create dataset.yaml file for YOLO training"""
        yaml_content = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'nc': len(self.classes),
            'names': self.classes
        }
        
        yaml_path = self.output_dir / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
        
        print(f"\nDataset configuration saved to: {yaml_path}")
        print(f"Total classes: {len(self.classes)}")


def main():
    """Main function to prepare dataset"""
    preparer = DatasetPreparer(
        augmented_dir="augmented_dataset",
        output_dir="yolo_dataset"
    )
    
    preparer.prepare_dataset()


if __name__ == "__main__":
    main()
