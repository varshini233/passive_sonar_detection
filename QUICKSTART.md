# 🚀 Quick Start Guide

## Get Started in 5 Minutes!

### Step 1: Install Dependencies (1 min)
```bash
cd passive_sonar_detection
pip install -r requirements.txt
```

### Step 2: Generate Demo Data (2 min)
```bash
python generate_demo_data.py
```

This creates 200 synthetic sonar samples in `demo_data/`

### Step 3: Launch Web App (1 min)
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

### Step 4: Try It Out! (1 min)
1. Click "Browse files" in the web interface
2. Select any `.wav` file from the `demo_data/` folder
3. Click "🔍 Analyze Audio"
4. View the detection results and explanations!

---

## 🎯 What You'll See

### Detection Results
- **Prediction**: Target or Noise
- **Confidence**: How sure the model is
- **Visual Explanation**: Heatmap showing important regions

### Analysis
- **Frequency Analysis**: Which frequencies were important
- **Temporal Analysis**: Which time periods were important
- **Overlaid View**: Combined visualization

---

## 🔧 Training Your Own Model (Optional)

If you have your own sonar data:

```bash
# 1. Organize your data
mkdir -p my_data
# Copy your audio files to my_data/
# Name them: target_*.wav and noise_*.wav

# 2. Edit train.py
# Change DATA_DIR = "demo_data" to DATA_DIR = "my_data"

# 3. Train
python train.py
```

Training takes 2-4 hours on GPU, 8-12 hours on CPU.

---

## 📱 Web Interface Features

### Main Tab: Detection
- Upload audio files
- View waveforms
- Get predictions with confidence
- See XAI explanations
- Analyze frequency and temporal patterns

### Batch Analysis Tab
- Upload multiple files
- Process all at once
- Get summary statistics
- Export results

### System Info Tab
- Model architecture details
- Performance metrics
- Technical specifications

---

## 💡 Tips

1. **For Best Results:**
   - Use audio clips 2-5 seconds long
   - Ensure audio is not clipped/distorted
   - WAV format is preferred

2. **Understanding Predictions:**
   - Confidence > 90%: High certainty
   - Confidence 70-90%: Moderate certainty
   - Confidence < 70%: Low certainty, review manually

3. **XAI Methods:**
   - Use "gradcam" for standard explanations
   - Use "gradcam++" for detailed analysis
   - Use "layercam" for temporal details

---

## 🐛 Troubleshooting

### App won't start?
```bash
# Check Python version
python --version  # Should be 3.8+

# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### No audio files in demo_data?
```bash
python generate_demo_data.py
```

### CUDA errors?
The system works on CPU. Set device to 'cpu' in the app if GPU errors occur.

---

## 🎓 Next Steps

1. **Try Different XAI Methods**: Compare gradcam, gradcam++, layercam
2. **Test Batch Processing**: Upload multiple files at once
3. **Train on Real Data**: Use your own sonar recordings
4. **Explore the Code**: Check out model.py, xai.py for implementation details

---

## 📚 Documentation

- Full README: `README.md`
- Code comments: Inline documentation in all files
- Academic references: See README references section

---

## 🎉 You're Ready!

Start detecting targets and understanding why the AI makes its decisions.

Happy detecting! 🌊