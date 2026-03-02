# Python Installation Guide for CropCare

## Python is Not Installed

You need to install Python before running the CropCare training pipeline.

## Installation Options

### Option 1: Install from Python.org (Recommended)

1. **Download Python:**
   - Go to https://www.python.org/downloads/
   - Download Python 3.11 or 3.12 (latest stable version)

2. **Install Python:**
   - Run the installer
   - **IMPORTANT:** Check the box "Add Python to PATH" during installation
   - Click "Install Now"

3. **Verify Installation:**
   ```powershell
   python --version
   pip --version
   ```

### Option 2: Install from Microsoft Store

1. Open Microsoft Store
2. Search for "Python 3.11" or "Python 3.12"
3. Click "Install"
4. After installation, verify:
   ```powershell
   python --version
   pip --version
   ```

### Option 3: Install via Anaconda/Miniconda (For Data Science)

1. Download Miniconda from: https://docs.conda.io/en/latest/miniconda.html
2. Run the installer
3. After installation, open "Anaconda Prompt" or restart PowerShell
4. Verify:
   ```powershell
   python --version
   pip --version
   ```

## After Installation

Once Python is installed, proceed with the CropCare setup:

```powershell
# Navigate to project directory
cd "C:\Users\Developer Head\Downloads\Dataset"

# Install dependencies
pip install -r requirements.txt

# Or if pip doesn't work, try:
python -m pip install -r requirements.txt
```

## Troubleshooting

### If `pip` still doesn't work after installing Python:

1. **Use `python -m pip` instead:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

2. **Check Python PATH:**
   - Open PowerShell as Administrator
   - Run: `[Environment]::SetEnvironmentVariable("Path", "$env:Path;C:\Python311;C:\Python311\Scripts", "User")`
   - Replace `C:\Python311` with your actual Python installation path
   - Restart PowerShell

3. **Find Python installation:**
   ```powershell
   Get-Command python | Select-Object -ExpandProperty Source
   ```

### If you get "Permission Denied" errors:

Run PowerShell as Administrator, or use:
```powershell
python -m pip install --user -r requirements.txt
```

## Quick Test

After installation, test with:
```powershell
python --version
python -m pip --version
python -c "print('Python is working!')"
```

## Next Steps

Once Python and pip are working:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the pipeline: `python run_pipeline.py`
3. Or follow the step-by-step guide in `QUICKSTART.md`
