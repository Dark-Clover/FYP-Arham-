"""
Test Script for CropCare Maize Model
Tests images to determine if they show a disease or nutrient deficiency
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse
from typing import List, Tuple, Dict

class ModelTester:
    def __init__(self, model_path="best_maize_model.pt", conf_threshold=0.25):
        """
        Initialize model tester
        
        Args:
            model_path: Path to trained model weights
            conf_threshold: Confidence threshold for predictions
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        print(f"Loading model: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        
        # Load class names from dataset.yaml if available
        self.class_names = self._load_class_names()
        
        # Categorize classes
        self.disease_classes = []
        self.nutrient_classes = []
        self._categorize_classes()
    
    def _load_class_names(self) -> List[str]:
        """Load class names from dataset.yaml"""
        dataset_yaml = Path("yolo_dataset/dataset.yaml")
        if dataset_yaml.exists():
            import yaml
            with open(dataset_yaml, 'r') as f:
                data = yaml.safe_load(f)
                return data.get('names', [])
        return []
    
    def _categorize_classes(self):
        """Categorize classes into diseases and nutrient deficiencies"""
        disease_keywords = ['disease', 'worm', 'rot', 'borer', 'herbicide']
        nutrient_keywords = ['nutrient', 'deficiency', 'AB', 'zinc', 'KAB', 'NAB', 'PAB', 'ZNAB', 'ALLAB']
        
        for i, class_name in enumerate(self.class_names):
            class_lower = class_name.lower()
            if any(keyword in class_lower for keyword in disease_keywords):
                self.disease_classes.append(i)
            elif any(keyword in class_lower for keyword in nutrient_keywords):
                self.nutrient_classes.append(i)
            else:
                # Default categorization based on folder structure
                if 'maizedisease' in class_name.lower():
                    self.disease_classes.append(i)
                elif 'maizenutrient' in class_name.lower():
                    self.nutrient_classes.append(i)
    
    def predict(self, image_path: str) -> Dict:
        """
        Predict on a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with prediction results
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found at {image_path}")
        
        # Run prediction
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            imgsz=640,
            save=False,
            verbose=False
        )
        
        # Process results
        result = results[0]
        
        predictions = {
            'image_path': str(image_path),
            'detections': [],
            'is_disease': False,
            'is_nutrient_deficiency': False,
            'confidence': 0.0,
            'predicted_class': None,
            'segmentation_available': False
        }
        
        if result.boxes is not None and len(result.boxes) > 0:
            # Get the highest confidence detection
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            best_idx = np.argmax(confidences)
            
            best_class = classes[best_idx]
            best_conf = float(confidences[best_idx])
            
            predictions['confidence'] = best_conf
            predictions['predicted_class'] = self.class_names[best_class] if best_class < len(self.class_names) else f"Class {best_class}"
            
            # Check if disease or nutrient deficiency
            if best_class in self.disease_classes:
                predictions['is_disease'] = True
            elif best_class in self.nutrient_classes:
                predictions['is_nutrient_deficiency'] = True
            
            # Collect all detections
            for i in range(len(result.boxes)):
                class_id = int(classes[i])
                conf = float(confidences[i])
                bbox = result.boxes.xyxy[i].cpu().numpy()
                
                det = {
                    'class_id': class_id,
                    'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f"Class {class_id}",
                    'confidence': conf,
                    'bbox': bbox.tolist(),
                    'is_disease': class_id in self.disease_classes,
                    'is_nutrient_deficiency': class_id in self.nutrient_classes
                }
                predictions['detections'].append(det)
        
        # Check for segmentation masks
        if result.masks is not None:
            predictions['segmentation_available'] = True
        
        return predictions
    
    def visualize_prediction(self, image_path: str, output_path: str = None, show=True):
        """
        Visualize prediction on image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            show: Whether to display the image
        """
        # Run prediction with visualization
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            imgsz=640,
            save=False,
            verbose=False
        )
        
        # Get annotated image
        annotated_image = results[0].plot()
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(str(output_path), annotated_image)
            print(f"Visualization saved to: {output_path}")
        
        # Show image
        if show:
            cv2.imshow('Prediction', annotated_image)
            print("Press any key to close the window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return annotated_image
    
    def test_image(self, image_path: str, visualize: bool = False):
        """
        Test a single image and print results
        
        Args:
            image_path: Path to image file
            visualize: Whether to visualize the prediction
        """
        print("=" * 60)
        print(f"Testing Image: {image_path}")
        print("=" * 60)
        
        # Get prediction
        prediction = self.predict(image_path)
        
        # Print results
        print(f"\nImage: {Path(image_path).name}")
        print(f"Confidence: {prediction['confidence']:.2%}")
        print(f"Predicted Class: {prediction['predicted_class']}")
        
        if prediction['is_disease']:
            print("\n✓ DETECTED: MAIZE DISEASE")
        elif prediction['is_nutrient_deficiency']:
            print("\n✓ DETECTED: NUTRIENT DEFICIENCY")
        else:
            print("\n⚠ Could not determine category")
        
        if len(prediction['detections']) > 1:
            print(f"\nTotal detections: {len(prediction['detections'])}")
            for i, det in enumerate(prediction['detections'], 1):
                print(f"  {i}. {det['class_name']} ({det['confidence']:.2%})")
        
        if prediction['segmentation_available']:
            print("\n✓ Segmentation mask available")
        
        # Visualize if requested
        if visualize:
            output_path = Path(image_path).parent / f"{Path(image_path).stem}_prediction.jpg"
            self.visualize_prediction(image_path, str(output_path), show=False)
        
        print("\n" + "=" * 60)
        
        return prediction
    
    def test_directory(self, directory_path: str, visualize: bool = False):
        """
        Test all images in a directory
        
        Args:
            directory_path: Path to directory containing images
            visualize: Whether to visualize predictions
        """
        directory_path = Path(directory_path)
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found at {directory_path}")
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        image_files = [f for f in directory_path.rglob('*') 
                      if f.suffix in image_extensions]
        
        if len(image_files) == 0:
            print(f"No images found in {directory_path}")
            return
        
        print(f"\nTesting {len(image_files)} images...")
        
        results = {
            'total': len(image_files),
            'diseases': 0,
            'nutrient_deficiencies': 0,
            'no_detection': 0
        }
        
        for image_file in image_files:
            try:
                prediction = self.predict(str(image_file))
                
                if prediction['is_disease']:
                    results['diseases'] += 1
                elif prediction['is_nutrient_deficiency']:
                    results['nutrient_deficiencies'] += 1
                else:
                    results['no_detection'] += 1
                
                if visualize:
                    output_path = image_file.parent / f"{image_file.stem}_prediction.jpg"
                    self.visualize_prediction(str(image_file), str(output_path), show=False)
            
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
                results['no_detection'] += 1
        
        # Print summary
        print("\n" + "=" * 60)
        print("Test Summary")
        print("=" * 60)
        print(f"Total images: {results['total']}")
        print(f"Diseases detected: {results['diseases']} ({results['diseases']/results['total']*100:.1f}%)")
        print(f"Nutrient deficiencies detected: {results['nutrient_deficiencies']} ({results['nutrient_deficiencies']/results['total']*100:.1f}%)")
        print(f"No detection: {results['no_detection']} ({results['no_detection']/results['total']*100:.1f}%)")
        print("=" * 60)
        
        return results


def main():
    """Main function to test model"""
    parser = argparse.ArgumentParser(description='Test CropCare Maize Detection Model')
    parser.add_argument('--model', type=str, default='best_maize_model.pt',
                       help='Path to trained model weights')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single image file')
    parser.add_argument('--directory', type=str, default=None,
                       help='Path to directory containing images')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize predictions')
    
    args = parser.parse_args()
    
    # Create tester
    tester = ModelTester(model_path=args.model, conf_threshold=args.conf)
    
    # Test single image or directory
    if args.image:
        tester.test_image(args.image, visualize=args.visualize)
    elif args.directory:
        tester.test_directory(args.directory, visualize=args.visualize)
    else:
        print("Error: Please provide either --image or --directory")
        print("Example: python test_model.py --image path/to/image.jpg")
        print("Example: python test_model.py --directory path/to/images/")


if __name__ == "__main__":
    main()
