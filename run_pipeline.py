"""
Complete Pipeline Runner for CropCare Maize Model Training
Runs all steps: augmentation -> preparation -> training -> optimization
"""

import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print("\n" + "=" * 60)
    print(f"{description}")
    print("=" * 60)
    print(f"Running: {command}")
    print()
    
    result = subprocess.run(command, shell=True)
    
    if result.returncode != 0:
        print(f"\nError: {description} failed!")
        return False
    
    print(f"\n✓ {description} completed successfully!")
    return True

def main():
    """Run the complete pipeline"""
    print("=" * 60)
    print("CropCare Maize Model Training Pipeline")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = Path("Dataset")
    if not dataset_path.exists():
        print("Error: Dataset folder not found!")
        print("Please ensure the Dataset folder exists in the current directory.")
        return
    
    # Step 1: Data Augmentation
    if not run_command("python data_augmentation.py", "Step 1: Data Augmentation"):
        print("\nPipeline stopped due to errors.")
        return
    
    # Step 2: Prepare Dataset
    if not run_command("python prepare_dataset.py", "Step 2: Dataset Preparation"):
        print("\nPipeline stopped due to errors.")
        return
    
    # Step 3: Train Model
    print("\n" + "=" * 60)
    print("Step 3: Model Training")
    print("=" * 60)
    print("\nThis step will take a while. Training parameters:")
    print("  - Epochs: 100")
    print("  - Model size: nano (n) - optimized for mobile")
    print("  - Batch size: 16")
    print("\nYou can monitor progress in the runs/maize_detection/ directory.")
    print()
    
    train_command = "python train_model.py --epochs 100 --batch-size 16 --model-size n"
    if not run_command(train_command, "Step 3: Model Training"):
        print("\nPipeline stopped due to errors.")
        return
    
    # Step 4: Optimize Model
    print("\n" + "=" * 60)
    print("Step 4: Model Optimization")
    print("=" * 60)
    print("\nOptimizing model for mobile deployment...")
    print()
    
    optimize_command = "python optimize_model.py --model best_maize_model.pt --quantize"
    if not run_command(optimize_command, "Step 4: Model Optimization"):
        print("\nPipeline stopped due to errors.")
        return
    
    # Summary
    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - Trained model: best_maize_model.pt")
    print("  - Optimized model: best_maize_model_quantized.onnx (or similar)")
    print("  - Training results: runs/maize_detection/")
    print("\nNext steps:")
    print("  1. Test the model: python test_model.py --image path/to/image.jpg")
    print("  2. Integrate the optimized ONNX model into your mobile app")
    print("=" * 60)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run complete CropCare training pipeline')
    parser.add_argument('--skip-augmentation', action='store_true',
                       help='Skip data augmentation step')
    parser.add_argument('--skip-preparation', action='store_true',
                       help='Skip dataset preparation step')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training step')
    parser.add_argument('--skip-optimization', action='store_true',
                       help='Skip optimization step')
    
    args = parser.parse_args()
    
    # Modify main to respect skip flags
    if args.skip_augmentation or args.skip_preparation or args.skip_training or args.skip_optimization:
        print("Note: Some steps will be skipped based on provided flags.")
    
    main()
