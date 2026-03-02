# CropCare - Quick Start Guide

## Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended, but CPU works too)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start (All Steps)

Run the complete pipeline automatically:

```bash
python run_pipeline.py
```

This will:
1. ✅ Augment your dataset
2. ✅ Prepare dataset for YOLO format
3. ✅ Train the model (takes time!)
4. ✅ Optimize model for mobile

## Step-by-Step Guide

### 1. Data Augmentation
```bash
python data_augmentation.py
```
**Time:** ~10-30 minutes (depends on dataset size)
**Output:** `augmented_dataset/` folder

### 2. Prepare Dataset
```bash
python prepare_dataset.py
```
**Time:** ~5-10 minutes
**Output:** `yolo_dataset/` folder with train/val splits

### 3. Train Model
```bash
python train_model.py --epochs 100 --batch-size 16 --model-size n
```
**Time:** ~1-4 hours (depends on GPU)
**Output:** `best_maize_model.pt`

**Tips:**
- Use `--model-size n` for mobile (smallest)
- Use `--model-size s` for better accuracy
- Reduce `--batch-size` if you get out-of-memory errors

### 4. Optimize Model
```bash
python optimize_model.py --model best_maize_model.pt --quantize
```
**Time:** ~1-2 minutes
**Output:** `best_maize_model_quantized.onnx` (ready for mobile!)

### 5. Test Model
```bash
# Test single image
python test_model.py --image path/to/image.jpg --visualize

# Test directory
python test_model.py --directory path/to/images/ --visualize
```

## Expected File Sizes

- **Original model (nano):** ~6 MB
- **ONNX model:** ~12 MB
- **Quantized ONNX:** ~3-4 MB ✅ (Best for mobile!)

## Troubleshooting

### "Out of memory" error
```bash
python train_model.py --batch-size 8 --model-size n
```

### "Dataset not found" error
Make sure your folder structure is:
```
Dataset/
├── Dataset/
│   ├── maizedisease/
│   └── maizenutrient/
```

### Low accuracy
- Train for more epochs: `--epochs 200`
- Use larger model: `--model-size s` or `--model-size m`
- Check if augmentation worked (check `augmented_dataset/` folder)

## Model Performance Tips

1. **For Mobile App:**
   - Use `--model-size n` (nano)
   - Always use `--quantize` flag
   - Model size will be ~3-4 MB

2. **For Higher Accuracy:**
   - Use `--model-size s` or `m`
   - Train for 200+ epochs
   - Use larger batch size if GPU allows

3. **Balanced Approach:**
   - Start with `--model-size s`
   - Train for 100 epochs
   - Quantize for deployment
   - Test on mobile device

## Next Steps

After training:
1. Test the model: `python test_model.py --image test.jpg`
2. Check accuracy in `runs/maize_detection/` folder
3. Use `best_maize_model_quantized.onnx` in your mobile app
4. Integrate using ONNX Runtime for Android/iOS

## Support

Check `README.md` for detailed documentation.
