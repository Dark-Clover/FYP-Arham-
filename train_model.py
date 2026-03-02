"""
Training Script for CropCare Maize Disease Detection Model
Trains YOLOv8 segmentation model for object detection and segmentation
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

class ModelTrainer:
    def __init__(self, dataset_yaml="yolo_dataset/dataset.yaml", model_size="n"):
        """
        Initialize model trainer
        
        Args:
            dataset_yaml: Path to dataset YAML file
            model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
                       Use 'n' or 's' for mobile deployment
        """
        self.dataset_yaml = dataset_yaml
        self.model_size = model_size
        self.model_name = f"yolov8{model_size}-seg.pt"
        
    def train(self, epochs=100, imgsz=640, batch_size=16, device=None):
        """
        Train the YOLOv8 segmentation model
        
        Args:
            epochs: Number of training epochs
            imgsz: Image size for training
            batch_size: Batch size
            device: Device to use ('cpu', 'cuda', or None for auto)
        """
        print("=" * 60)
        print("CropCare Maize Model Training")
        print("=" * 60)
        
        # Check if dataset exists
        if not Path(self.dataset_yaml).exists():
            print(f"Error: Dataset YAML not found at {self.dataset_yaml}")
            print("Please run prepare_dataset.py first!")
            return
        
        # Set device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"\nUsing device: {device}")
        print(f"Model: {self.model_name}")
        print(f"Dataset: {self.dataset_yaml}")
        
        # Load pre-trained YOLOv8 segmentation model
        print(f"\nLoading pre-trained model: {self.model_name}")
        model = YOLO(self.model_name)
        
        # Training parameters
        train_params = {
            'data': self.dataset_yaml,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch_size,
            'device': device,
            'project': 'runs',
            'name': 'maize_detection',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'AdamW',
            'lr0': 0.001,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 1.0,
            'label_smoothing': 0.0,
            'nbs': 64,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0,
            'save': True,
            'save_period': 10,
            'val': True,
            'plots': True,
            'verbose': True,
        }
        
        print("\nStarting training...")
        print(f"Epochs: {epochs}")
        print(f"Image size: {imgsz}")
        print(f"Batch size: {batch_size}")
        
        # Train the model
        results = model.train(**train_params)
        
        # Save best model
        best_model_path = Path('runs/maize_detection/weights/best.pt')
        if best_model_path.exists():
            # Copy to project root for easy access
            import shutil
            shutil.copy2(best_model_path, 'best_maize_model.pt')
            print(f"\nBest model saved to: best_maize_model.pt")
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        print(f"\nModel metrics:")
        print(f"  - mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  - mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"\nTraining results saved to: runs/maize_detection/")
        
        return model, results


def main():
    """Main function to train the model"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train CropCare Maize Detection Model')
    parser.add_argument('--dataset', type=str, default='yolo_dataset/dataset.yaml',
                       help='Path to dataset YAML file')
    parser.add_argument('--model-size', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size: n (nano), s (small), m (medium), l (large), x (xlarge)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size for training')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cpu, cuda, or None for auto)')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = ModelTrainer(
        dataset_yaml=args.dataset,
        model_size=args.model_size
    )
    
    # Train model
    trainer.train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
