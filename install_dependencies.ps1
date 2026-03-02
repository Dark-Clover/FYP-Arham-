# CropCare Dependency Installation Script for Windows
# This script installs dependencies while avoiding C++ compilation issues

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "CropCare Dependency Installation" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "Error: Python not found!" -ForegroundColor Red
    Write-Host "Please install Python first. See INSTALLATION.md" -ForegroundColor Red
    exit 1
}

# Upgrade pip first
Write-Host ""
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet

# Install core packages first (these usually have pre-built wheels)
Write-Host ""
Write-Host "Installing core packages..." -ForegroundColor Yellow
Write-Host "  - numpy, Pillow, tqdm..." -ForegroundColor Gray
python -m pip install numpy>=1.24.0 Pillow>=9.5.0 tqdm>=4.65.0 --quiet

Write-Host "  - opencv-python..." -ForegroundColor Gray
python -m pip install opencv-python>=4.8.0 --quiet

Write-Host "  - PyYAML..." -ForegroundColor Gray
python -m pip install pyyaml>=6.0 --quiet

# Install PyTorch (check if CUDA is available)
Write-Host ""
Write-Host "Installing PyTorch..." -ForegroundColor Yellow
Write-Host "  Checking for CUDA..." -ForegroundColor Gray
$cudaAvailable = $false
try {
    $nvidia = nvidia-smi 2>&1
    if ($LASTEXITCODE -eq 0) {
        $cudaAvailable = $true
        Write-Host "  CUDA detected! Installing PyTorch with CUDA support..." -ForegroundColor Green
        python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --quiet
    } else {
        throw "No CUDA"
    }
} catch {
    Write-Host "  No CUDA detected. Installing CPU-only PyTorch..." -ForegroundColor Yellow
    python -m pip install torch>=2.0.0 torchvision>=0.15.0 --quiet
}

# Install ML packages
Write-Host ""
Write-Host "Installing ML packages..." -ForegroundColor Yellow
Write-Host "  - scikit-learn..." -ForegroundColor Gray
python -m pip install scikit-learn>=1.3.0 --quiet

Write-Host "  - pandas..." -ForegroundColor Gray
python -m pip install pandas>=2.0.0 --quiet

Write-Host "  - albumentations..." -ForegroundColor Gray
python -m pip install albumentations>=1.3.0 --quiet

# Install ultralytics (YOLOv8) - this is the main package
Write-Host ""
Write-Host "Installing YOLOv8 (ultralytics)..." -ForegroundColor Yellow
Write-Host "  This may take a few minutes..." -ForegroundColor Gray
python -m pip install ultralytics>=8.0.0 --quiet

# Install ONNX packages
Write-Host ""
Write-Host "Installing ONNX packages..." -ForegroundColor Yellow
Write-Host "  - onnx..." -ForegroundColor Gray
python -m pip install onnx>=1.14.0 --quiet

Write-Host "  - onnxruntime..." -ForegroundColor Gray
python -m pip install onnxruntime>=1.15.0 --quiet

Write-Host "  - onnxsim..." -ForegroundColor Gray
python -m pip install onnxsim>=0.4.0 --quiet

# Verify installation
Write-Host ""
Write-Host "Verifying installation..." -ForegroundColor Yellow
try {
    python -c "import ultralytics; print('✓ YOLOv8 installed successfully')" 2>&1
    python -c "import torch; print('✓ PyTorch installed successfully')" 2>&1
    python -c "import cv2; print('✓ OpenCV installed successfully')" 2>&1
    python -c "import albumentations; print('✓ Albumentations installed successfully')" 2>&1
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "Installation Complete!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "You can now run:" -ForegroundColor Cyan
    Write-Host "  python run_pipeline.py" -ForegroundColor White
} catch {
    Write-Host ""
    Write-Host "Warning: Some packages may not have installed correctly." -ForegroundColor Yellow
    Write-Host "Try installing manually: python -m pip install -r requirements.txt" -ForegroundColor Yellow
}
