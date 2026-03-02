# CropCare - Maize Disease Detection Model

A machine learning pipeline for detecting maize diseases and nutrient deficiencies using object detection and segmentation. This project trains a YOLOv8 segmentation model optimized for mobile deployment.

## Project Structure

```
Dataset/
├── Dataset/
│   ├── maizedisease/          # Maize disease images
│   │   ├── fall army worm/
│   │   ├── herbicide burn/
│   │   ├── maize ear rot/
│   │   ├── maize fall armyworm/
│   │   ├── maize stem borer/
│   │   └── multiple/
│   └── maizenutrient/          # Maize nutrient deficiency images
│       ├── ALLAB/
│       ├── KAB/
│       ├── NAB/
│       ├── PAB/
│       ├── zinc deficiency/
│       └── ZNAB/
├── data_augmentation.py        # Data augmentation script
├── prepare_dataset.py          # Dataset preparation for YOLO format
├── train_model.py              # Model training script
├── optimize_model.py           # Model optimization for mobile
├── test_model.py               # Model testing script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "import ultralytics; print('YOLOv8 installed successfully')"
   ```

## Usage

### Step 1: Data Augmentation

Apply data augmentation to increase dataset diversity:

```bash
python data_augmentation.py
```

This will:
- Apply rotations, flips, brightness/contrast adjustments
- Add noise and blur effects
- Simulate different lighting conditions
- Create augmented images in `augmented_dataset/` directory

**Output:** `augmented_dataset/` folder with augmented images

### Step 2: Prepare Dataset for YOLO Format

Convert the augmented dataset to YOLO segmentation format:

```bash
python prepare_dataset.py
```

This will:
- Organize images into train/val splits
- Create YOLO format annotations (bounding boxes + segmentation masks)
- Generate `dataset.yaml` configuration file
- Save dataset in `yolo_dataset/` directory

**Output:** `yolo_dataset/` folder with train/val splits and annotations

### Step 3: Train the Model

Train the YOLOv8 segmentation model:

```bash
python train_model.py --epochs 100 --batch-size 16 --model-size n
```

**Parameters:**
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 16, adjust based on GPU memory)
- `--model-size`: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
  - Use 'n' or 's' for mobile deployment
- `--imgsz`: Image size (default: 640)
- `--device`: Device to use ('cpu', 'cuda', or None for auto)

**Output:** 
- Trained model weights: `best_maize_model.pt`
- Training logs and plots: `runs/maize_detection/`

### Step 4: Optimize Model for Mobile

Optimize the trained model for mobile deployment:

```bash
python optimize_model.py --model best_maize_model.pt --quantize
```

This will:
- Export model to ONNX format
- Simplify the ONNX model
- Quantize the model (optional, reduces size significantly)

**Output:**
- ONNX model: `best_maize_model.onnx` or `best_maize_model_simplified.onnx`
- Quantized model: `best_maize_model_quantized.onnx` (if --quantize flag used)

### Step 5: Test the Model

Test the model on images:

**Test a single image:**
```bash
python test_model.py --image path/to/image.jpg --visualize
```

**Test a directory of images:**
```bash
python test_model.py --directory path/to/images/ --visualize
```

**Parameters:**
- `--model`: Path to model weights (default: `best_maize_model.pt`)
- `--image`: Path to single image file
- `--directory`: Path to directory containing images
- `--conf`: Confidence threshold (default: 0.25)
- `--visualize`: Save visualization images

**Output:**
- Prediction results printed to console
- Visualization images saved (if --visualize flag used)

## Model Architecture

The project uses **YOLOv8 Segmentation** model, which provides:
- **Object Detection**: Identifies and locates diseases/deficiencies
- **Segmentation**: Creates pixel-level masks for precise boundaries
- **Mobile Optimization**: Small model sizes suitable for mobile apps

## Dataset Classes

### Diseases:
- Fall Army Worm
- Herbicide Burn
- Maize Ear Rot
- Maize Fall Armyworm
- Maize Stem Borer
- Multiple (multiple diseases)

### Nutrient Deficiencies:
- ALLAB (All nutrient deficiencies)
- KAB (Potassium deficiency)
- NAB (Nitrogen deficiency)
- PAB (Phosphorus deficiency)
- ZNAB (Zinc deficiency)
- Zinc Deficiency

## Model Optimization Tips

1. **For Mobile Deployment:**
   - Use model size 'n' (nano) or 's' (small)
   - Enable quantization (`--quantize`)
   - Use simplified ONNX model
   - Consider reducing image size (e.g., 416 instead of 640)

2. **For Higher Accuracy:**
   - Use larger model size ('m', 'l', or 'x')
   - Train for more epochs
   - Increase image size
   - Use more data augmentation

3. **Balancing Size and Accuracy:**
   - Start with 's' (small) model
   - Train for 100-200 epochs
   - Use quantization for final deployment
   - Test on mobile device to ensure acceptable performance

## Troubleshooting

### Out of Memory Errors
- Reduce batch size: `--batch-size 8` or `--batch-size 4`
- Use smaller model: `--model-size n`
- Reduce image size: `--imgsz 416`

### Low Accuracy
- Increase training epochs
- Check data augmentation is working
- Verify dataset split (train/val)
- Try larger model size

### Model Too Large for Mobile
- Use quantization: `--quantize`
- Use smaller model: `--model-size n`
- Reduce image size during export

## Integration with Mobile App

The optimized ONNX model can be integrated into mobile apps using:

- **Android**: ONNX Runtime for Android
- **iOS**: ONNX Runtime for iOS
- **React Native**: react-native-onnxruntime
- **Flutter**: onnxruntime_flutter

Example inference code will be similar to:
```python
import onnxruntime as ort
import numpy as np
import cv2

# Load model
session = ort.InferenceSession("best_maize_model_quantized.onnx")

# Preprocess image
image = cv2.imread("test_image.jpg")
image = cv2.resize(image, (640, 640))
image = image.astype(np.float32) / 255.0
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, axis=0)

# Run inference
outputs = session.run(None, {"images": image})
```

## License

This project is part of the CropCare mobile application.

## Contact

For questions or issues, please refer to the project repository.
