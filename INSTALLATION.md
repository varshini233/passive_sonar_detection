# Installation and Usage Guide

## Complete Step-by-Step Instructions

---

## Table of Contents
1. [System Requirements](#system-requirements)
2. [Installation Methods](#installation-methods)
3. [Verification](#verification)
4. [Usage Examples](#usage-examples)
5. [Troubleshooting](#troubleshooting)

---

## System Requirements

### Minimum Requirements
- **OS**: Windows 10/11, Linux (Ubuntu 18.04+), macOS 10.14+
- **CPU**: Intel Core i5 or equivalent (4 cores)
- **RAM**: 8 GB
- **Storage**: 5 GB free space
- **Python**: 3.8 or higher

### Recommended Requirements
- **OS**: Linux (Ubuntu 20.04+)
- **CPU**: Intel Core i7 or equivalent (8 cores)
- **RAM**: 16 GB
- **GPU**: NVIDIA GPU with 4GB+ VRAM (CUDA support)
- **Storage**: 10 GB free space
- **Python**: 3.9 or 3.10

---

## Installation Methods

### Method 1: Automated Setup (Recommended)

**Step 1**: Extract the project
```bash
# If you have a zip file
unzip passive_sonar_detection.zip
cd passive_sonar_detection
```

**Step 2**: Run automated setup
```bash
# On Linux/Mac
python3 setup.py

# On Windows
python setup.py
```

The script will:
- ✓ Check Python version
- ✓ Create directories
- ✓ Install dependencies
- ✓ Generate demo data
- ✓ Test imports
- ✓ Create sample scripts

**Step 3**: Verify installation
```bash
python test_system.py
```

### Method 2: Manual Installation

**Step 1**: Create virtual environment (recommended)
```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**Step 2**: Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Step 3**: Create directories
```bash
mkdir -p checkpoints demo_data outputs/predictions outputs/explanations
```

**Step 4**: Generate demo data
```bash
python generate_demo_data.py
```

**Step 5**: Test installation
```bash
python test_system.py
```

### Method 3: Docker Installation (Advanced)

Create a `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create directories
RUN mkdir -p checkpoints demo_data outputs

# Generate demo data
RUN python generate_demo_data.py

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

Build and run:
```bash
docker build -t sonar-detection .
docker run -p 8501:8501 sonar-detection
```

---

## Verification

### Quick Test
```bash
python test_system.py
```

Expected output:
```
==================================================================
  PASSIVE SONAR DETECTION SYSTEM - COMPREHENSIVE TEST SUITE
==================================================================

==================================================================
  TEST: Import Testing
==================================================================
✓ PASSED PyTorch
✓ PASSED NumPy
✓ PASSED Librosa
...

Results: 8/8 tests passed (100.0%)
🎉 All tests passed! System is ready to use.
```

### Manual Verification

**Test 1: Model Creation**
```python
from model import create_model
model = create_model()
print("✓ Model created successfully")
```

**Test 2: Audio Processing**
```python
from audio_processing import AudioPreprocessor
preprocessor = AudioPreprocessor()
spec = preprocessor.preprocess_audio('demo_data/target_0001.wav')
print(f"✓ Spectrogram shape: {spec.shape}")
```

**Test 3: Web Interface**
```bash
streamlit run app.py
```
Open browser to `http://localhost:8501`

---

## Usage Examples

### Example 1: Web Interface (Easiest)

```bash
# Start the web interface
streamlit run app.py
```

Then:
1. Open browser to `http://localhost:8501`
2. Click "Browse files"
3. Select audio file from `demo_data/`
4. Click "🔍 Analyze Audio"
5. View results and explanations

### Example 2: Python Script

```python
import torch
from model import create_model
from audio_processing import AudioPreprocessor
from xai import get_explanation

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = create_model().to(device)
preprocessor = AudioPreprocessor()

# Process audio
audio_path = 'demo_data/target_0001.wav'
spec = preprocessor.preprocess_audio(audio_path)
input_tensor = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0).to(device)

# Get prediction
model.eval()
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)[0]
    prediction = output.argmax(dim=1).item()
    confidence = probabilities[prediction].item()

# Get explanation
explanation = get_explanation(model, input_tensor, spec, method='gradcam')

# Print results
class_names = ['Noise', 'Target']
print(f"Prediction: {class_names[prediction]}")
print(f"Confidence: {confidence*100:.2f}%")
print(f"Target Probability: {probabilities[1].item()*100:.2f}%")
```

### Example 3: Batch Processing

```python
from pathlib import Path
import torch
from model import create_model
from audio_processing import AudioPreprocessor

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = create_model().to(device)
model.eval()
preprocessor = AudioPreprocessor()

# Get all audio files
audio_dir = Path('demo_data')
audio_files = list(audio_dir.glob('*.wav'))

# Process each file
results = []
for audio_path in audio_files:
    # Preprocess
    spec = preprocessor.preprocess_audio(str(audio_path))
    input_tensor = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        pred = output.argmax(dim=1).item()
        conf = torch.softmax(output, dim=1)[0, pred].item()
    
    results.append({
        'filename': audio_path.name,
        'prediction': 'Target' if pred == 1 else 'Noise',
        'confidence': f"{conf*100:.2f}%"
    })

# Print results
for r in results:
    print(f"{r['filename']:30} {r['prediction']:10} {r['confidence']}")
```

### Example 4: Training on Custom Data

```python
from train import prepare_data, Trainer
from model import create_model

# Organize your data:
# my_data/
#   ├── target_001.wav
#   ├── target_002.wav
#   ├── noise_001.wav
#   └── noise_002.wav

# Prepare data
train_loader, val_loader, preprocessor = prepare_data(
    'my_data',
    batch_size=16,
    val_split=0.2
)

# Create model
model = create_model()

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device='cuda',
    learning_rate=0.001,
    num_epochs=50
)

# Train
trainer.train()
```

---

## Troubleshooting

### Common Issues

#### Issue 1: "ModuleNotFoundError"
```
Error: ModuleNotFoundError: No module named 'torch'
```

**Solution**:
```bash
pip install -r requirements.txt
```

#### Issue 2: "CUDA out of memory"
```
Error: RuntimeError: CUDA out of memory
```

**Solution**:
```python
# In train.py or your script, reduce batch size
BATCH_SIZE = 8  # Instead of 16

# Or use CPU
DEVICE = 'cpu'
```

#### Issue 3: "librosa error"
```
Error: NoBackendError
```

**Solution**:
```bash
pip install soundfile
# Or
pip install audioread
```

#### Issue 4: Streamlit won't start
```
Error: streamlit: command not found
```

**Solution**:
```bash
pip install streamlit
# Or ensure virtual environment is activated
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

#### Issue 5: Demo data not found
```
Error: FileNotFoundError: demo_data/
```

**Solution**:
```bash
python generate_demo_data.py
```

#### Issue 6: Low accuracy
**Possible causes**:
- Insufficient training data
- Data quality issues
- Model not trained

**Solutions**:
1. Generate more data: `python generate_demo_data.py` (increase n_samples)
2. Train the model: `python train.py`
3. Use pretrained checkpoint if available

### Getting Help

1. **Check documentation**:
   - README.md
   - QUICKSTART.md
   - Code comments

2. **Run tests**:
   ```bash
   python test_system.py
   ```

3. **Check logs**:
   ```bash
   # Check streamlit logs
   cat ~/.streamlit/streamlit.log
   ```

4. **Verify environment**:
   ```bash
   python --version
   pip list
   ```

---

## Advanced Configuration

### Custom Audio Settings

Edit `config.ini`:
```ini
[audio_processing]
sample_rate = 22050
n_mels = 128
fmin = 20
fmax = 8000
```

### Model Hyperparameters

Edit `config.ini`:
```ini
[training]
batch_size = 16
learning_rate = 0.001
num_epochs = 50
```

### XAI Settings

Edit `config.ini`:
```ini
[xai]
default_method = gradcam
colormap = jet
overlay_alpha = 0.4
```

---

## Performance Optimization

### For Faster Training
1. Use GPU: `DEVICE = 'cuda'`
2. Increase batch size: `BATCH_SIZE = 32`
3. Use mixed precision training
4. Reduce number of workers if memory limited

### For Faster Inference
1. Reduce batch size if memory limited
2. Use model.eval() mode
3. Disable gradient computation: `with torch.no_grad()`
4. Use TorchScript for deployment

### For Limited Memory
1. Reduce batch size: `BATCH_SIZE = 4`
2. Use CPU: `DEVICE = 'cpu'`
3. Clear cache: `torch.cuda.empty_cache()`

---

## Next Steps

After successful installation:

1. **Explore the Web Interface**
   ```bash
   streamlit run app.py
   ```

2. **Try Different Audio Files**
   - Upload your own sonar recordings
   - Test with demo data

3. **Train on Your Data**
   - Organize your audio files
   - Run training: `python train.py`

4. **Experiment with XAI Methods**
   - Compare gradcam, gradcam++, layercam
   - Analyze frequency patterns

5. **Review Documentation**
   - Read DRDO_PRESENTATION.md
   - Check code comments
   - Explore examples

---

## Support

For technical support:
- Review error messages
- Check troubleshooting section
- Run test suite
- Review code documentation

---

## Version History

- **v1.0.0** (February 2026)
  - Initial release
  - Core detection system
  - XAI implementation
  - Web interface
  - Demo data generation

---

**Installation guide last updated**: February 2026