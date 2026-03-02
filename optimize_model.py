"""
Model Optimization Script for Mobile Deployment
Optimizes the trained model to reduce size and improve inference speed
"""

import torch
from pathlib import Path
from ultralytics import YOLO
import onnx
import onnxruntime as ort
from onnxsim import simplify

class ModelOptimizer:
    def __init__(self, model_path="best_maize_model.pt"):
        """
        Initialize model optimizer
        
        Args:
            model_path: Path to trained model weights
        """
        self.model_path = Path(model_path)
        
    def export_onnx(self, imgsz=640, simplify_model=True, dynamic=False):
        """
        Export model to ONNX format for mobile deployment
        
        Args:
            imgsz: Image size for export
            simplify_model: Whether to simplify the ONNX model
            dynamic: Whether to use dynamic batch size
        """
        if not self.model_path.exists():
            print(f"Error: Model not found at {self.model_path}")
            return None
        
        print("=" * 60)
        print("Exporting Model to ONNX Format")
        print("=" * 60)
        
        # Load model
        print(f"\nLoading model: {self.model_path}")
        model = YOLO(str(self.model_path))
        
        # Export to ONNX
        onnx_path = self.model_path.parent / f"{self.model_path.stem}.onnx"
        
        print(f"\nExporting to ONNX...")
        print(f"Image size: {imgsz}")
        print(f"Dynamic batch: {dynamic}")
        
        success = model.export(
            format='onnx',
            imgsz=imgsz,
            dynamic=dynamic,
            simplify=False,  # We'll simplify manually for better control
            opset=12,  # Use opset 12 for better mobile compatibility
        )
        
        if success:
            exported_path = self.model_path.parent / f"{self.model_path.stem}.onnx"
            print(f"\nONNX model exported to: {exported_path}")
            
            # Simplify ONNX model if requested
            if simplify_model:
                print("\nSimplifying ONNX model...")
                try:
                    onnx_model = onnx.load(str(exported_path))
                    simplified_model, check = simplify(onnx_model)
                    
                    if check:
                        simplified_path = self.model_path.parent / f"{self.model_path.stem}_simplified.onnx"
                        onnx.save(simplified_model, str(simplified_path))
                        print(f"Simplified model saved to: {simplified_path}")
                        
                        # Compare sizes
                        original_size = exported_path.stat().st_size / (1024 * 1024)
                        simplified_size = simplified_path.stat().st_size / (1024 * 1024)
                        print(f"\nModel sizes:")
                        print(f"  Original: {original_size:.2f} MB")
                        print(f"  Simplified: {simplified_size:.2f} MB")
                        print(f"  Reduction: {((original_size - simplified_size) / original_size * 100):.1f}%")
                        
                        return simplified_path
                    else:
                        print("Warning: Model simplification check failed")
                except Exception as e:
                    print(f"Warning: Could not simplify model: {e}")
            
            return exported_path
        else:
            print("Error: ONNX export failed")
            return None
    
    def export_torchscript(self, imgsz=640):
        """
        Export model to TorchScript format
        
        Args:
            imgsz: Image size for export
        """
        if not self.model_path.exists():
            print(f"Error: Model not found at {self.model_path}")
            return None
        
        print("=" * 60)
        print("Exporting Model to TorchScript Format")
        print("=" * 60)
        
        # Load model
        print(f"\nLoading model: {self.model_path}")
        model = YOLO(str(self.model_path))
        
        # Export to TorchScript
        print(f"\nExporting to TorchScript...")
        print(f"Image size: {imgsz}")
        
        success = model.export(
            format='torchscript',
            imgsz=imgsz,
        )
        
        if success:
            exported_path = self.model_path.parent / f"{self.model_path.stem}.torchscript"
            print(f"\nTorchScript model exported to: {exported_path}")
            return exported_path
        else:
            print("Error: TorchScript export failed")
            return None
    
    def quantize_model(self, onnx_path=None, quantization_type='int8'):
        """
        Quantize model to reduce size and improve inference speed
        
        Args:
            onnx_path: Path to ONNX model (if None, uses default)
            quantization_type: Type of quantization ('int8', 'uint8', 'float16')
        """
        if onnx_path is None:
            onnx_path = self.model_path.parent / f"{self.model_path.stem}.onnx"
        
        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            print(f"Error: ONNX model not found at {onnx_path}")
            print("Please export to ONNX first!")
            return None
        
        print("=" * 60)
        print(f"Quantizing Model ({quantization_type})")
        print("=" * 60)
        
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            # Quantize model
            quantized_path = onnx_path.parent / f"{onnx_path.stem}_quantized.onnx"
            
            print(f"\nQuantizing model...")
            print(f"Quantization type: {quantization_type}")
            
            quantize_dynamic(
                model_input=str(onnx_path),
                model_output=str(quantized_path),
                weight_type=QuantType.QUInt8 if quantization_type == 'uint8' else QuantType.QInt8
            )
            
            # Compare sizes
            original_size = onnx_path.stat().st_size / (1024 * 1024)
            quantized_size = quantized_path.stat().st_size / (1024 * 1024)
            
            print(f"\nQuantized model saved to: {quantized_path}")
            print(f"\nModel sizes:")
            print(f"  Original: {original_size:.2f} MB")
            print(f"  Quantized: {quantized_size:.2f} MB")
            print(f"  Reduction: {((original_size - quantized_size) / original_size * 100):.1f}%")
            
            return quantized_path
            
        except ImportError:
            print("Error: onnxruntime quantization not available")
            print("Install with: pip install onnxruntime")
            return None
        except Exception as e:
            print(f"Error during quantization: {e}")
            return None
    
    def optimize_all(self, imgsz=640, quantize=True):
        """
        Perform all optimization steps
        
        Args:
            imgsz: Image size for export
            quantize: Whether to quantize the model
        """
        print("=" * 60)
        print("Full Model Optimization Pipeline")
        print("=" * 60)
        
        # Export to ONNX
        onnx_path = self.export_onnx(imgsz=imgsz, simplify_model=True)
        
        if onnx_path:
            # Quantize if requested
            if quantize:
                quantized_path = self.quantize_model(onnx_path)
                if quantized_path:
                    print(f"\n✓ Optimized model ready for mobile deployment: {quantized_path}")
                    return quantized_path
            
            print(f"\n✓ Optimized model ready for mobile deployment: {onnx_path}")
            return onnx_path
        
        return None


def main():
    """Main function to optimize model"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Optimize CropCare Maize Detection Model')
    parser.add_argument('--model', type=str, default='best_maize_model.pt',
                       help='Path to trained model weights')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size for export')
    parser.add_argument('--format', type=str, default='onnx', choices=['onnx', 'torchscript', 'all'],
                       help='Export format')
    parser.add_argument('--quantize', action='store_true',
                       help='Quantize the model')
    parser.add_argument('--no-simplify', action='store_true',
                       help='Skip ONNX simplification')
    
    args = parser.parse_args()
    
    # Create optimizer
    optimizer = ModelOptimizer(model_path=args.model)
    
    if args.format == 'onnx' or args.format == 'all':
        onnx_path = optimizer.export_onnx(
            imgsz=args.imgsz,
            simplify_model=not args.no_simplify
        )
        
        if args.quantize and onnx_path:
            optimizer.quantize_model(onnx_path)
    
    if args.format == 'torchscript' or args.format == 'all':
        optimizer.export_torchscript(imgsz=args.imgsz)


if __name__ == "__main__":
    main()
