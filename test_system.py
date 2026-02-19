"""
Comprehensive Test Suite
Tests all components of the passive sonar detection system
"""

import sys
import torch
import numpy as np
from pathlib import Path
import tempfile
import soundfile as sf


def print_test_header(test_name):
    """Print test header"""
    print("\n" + "="*70)
    print(f"  TEST: {test_name}")
    print("="*70)


def print_test_result(passed, message=""):
    """Print test result"""
    if passed:
        print(f"✓ PASSED {message}")
    else:
        print(f"✗ FAILED {message}")
    return passed


def test_imports():
    """Test all required imports"""
    print_test_header("Import Testing")
    
    required_modules = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'librosa': 'Librosa',
        'streamlit': 'Streamlit',
        'matplotlib': 'Matplotlib',
        'scipy': 'SciPy',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'soundfile': 'SoundFile',
        'sklearn': 'Scikit-learn',
        'plotly': 'Plotly'
    }
    
    all_passed = True
    for module, name in required_modules.items():
        try:
            __import__(module)
            print_test_result(True, f"{name}")
        except ImportError as e:
            print_test_result(False, f"{name} - {e}")
            all_passed = False
    
    return all_passed


def test_model_creation():
    """Test model creation"""
    print_test_header("Model Creation")
    
    try:
        from model import create_model
        
        # Test model creation
        model = create_model(num_classes=2, dropout_rate=0.5)
        print_test_result(True, "Model instantiation")
        
        # Test model forward pass
        dummy_input = torch.randn(1, 1, 128, 128)
        output = model(dummy_input)
        
        passed = output.shape == (1, 2)
        print_test_result(passed, f"Model forward pass - output shape: {output.shape}")
        
        # Test parameter count
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {num_params:,}")
        
        return passed
    
    except Exception as e:
        print_test_result(False, f"Error: {e}")
        return False


def test_audio_preprocessing():
    """Test audio preprocessing"""
    print_test_header("Audio Preprocessing")
    
    try:
        from audio_processing import AudioPreprocessor
        
        preprocessor = AudioPreprocessor()
        print_test_result(True, "Preprocessor creation")
        
        # Create temporary audio file
        sr = 22050
        duration = 3.0
        audio_data = np.random.randn(int(sr * duration))
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            sf.write(tmp.name, audio_data, sr)
            tmp_path = tmp.name
        
        try:
            # Test preprocessing
            spec = preprocessor.preprocess_audio(tmp_path, apply_filter=True)
            passed = spec.shape == (128, 128)
            print_test_result(passed, f"Spectrogram generation - shape: {spec.shape}")
            
            # Test value range
            in_range = (spec.min() >= 0) and (spec.max() <= 1)
            print_test_result(in_range, f"Value normalization - range: [{spec.min():.3f}, {spec.max():.3f}]")
            
            return passed and in_range
        
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    except Exception as e:
        print_test_result(False, f"Error: {e}")
        return False


def test_xai_methods():
    """Test XAI methods"""
    print_test_header("Explainable AI Methods")
    
    try:
        from model import create_model
        from xai import GradCAM, GradCAMPlusPlus, LayerCAM
        
        model = create_model()
        input_tensor = torch.randn(1, 1, 128, 128)
        
        # Test Grad-CAM
        try:
            gradcam = GradCAM(model, model.layer4)
            cam, target_class = gradcam.generate_cam(input_tensor)
            passed = cam.shape == (4, 4) and cam.min() >= 0 and cam.max() <= 1
            print_test_result(passed, f"Grad-CAM - CAM shape: {cam.shape}")
        except Exception as e:
            print_test_result(False, f"Grad-CAM error: {e}")
            passed = False
        
        # Test Grad-CAM++
        try:
            gradcampp = GradCAMPlusPlus(model, model.layer4)
            cam, target_class = gradcampp.generate_cam(input_tensor)
            passed2 = cam.shape == (4, 4) and cam.min() >= 0 and cam.max() <= 1
            print_test_result(passed2, f"Grad-CAM++ - CAM shape: {cam.shape}")
        except Exception as e:
            print_test_result(False, f"Grad-CAM++ error: {e}")
            passed2 = False
        
        # Test Layer-CAM
        try:
            layercam = LayerCAM(model, model.layer4)
            cam, target_class = layercam.generate_cam(input_tensor)
            passed3 = cam.shape == (4, 4) and cam.min() >= 0 and cam.max() <= 1
            print_test_result(passed3, f"Layer-CAM - CAM shape: {cam.shape}")
        except Exception as e:
            print_test_result(False, f"Layer-CAM error: {e}")
            passed3 = False
        
        return passed and passed2 and passed3
    
    except Exception as e:
        print_test_result(False, f"Error: {e}")
        return False


def test_data_generation():
    """Test synthetic data generation"""
    print_test_header("Synthetic Data Generation")
    
    try:
        from generate_demo_data import SonarSignalGenerator
        
        generator = SonarSignalGenerator()
        print_test_result(True, "Generator creation")
        
        # Test ocean noise
        noise = generator.generate_ocean_noise()
        passed1 = len(noise) == generator.n_samples
        print_test_result(passed1, f"Ocean noise - length: {len(noise)}")
        
        # Test propeller signature
        prop = generator.generate_propeller_signature()
        passed2 = len(prop) == generator.n_samples
        print_test_result(passed2, f"Propeller signature - length: {len(prop)}")
        
        # Test target signal
        target = generator.generate_target_signal('surface')
        passed3 = len(target) == generator.n_samples and abs(target.max()) <= 1.0
        print_test_result(passed3, f"Target signal - normalized: {abs(target.max()) <= 1.0}")
        
        # Test noise only
        noise_only = generator.generate_noise_only()
        passed4 = len(noise_only) == generator.n_samples and abs(noise_only.max()) <= 1.0
        print_test_result(passed4, f"Noise signal - normalized: {abs(noise_only.max()) <= 1.0}")
        
        return passed1 and passed2 and passed3 and passed4
    
    except Exception as e:
        print_test_result(False, f"Error: {e}")
        return False


def test_training_components():
    """Test training components"""
    print_test_header("Training Components")
    
    try:
        from train import SonarDataset, Trainer
        from audio_processing import AudioPreprocessor
        
        # Create temporary data
        preprocessor = AudioPreprocessor()
        temp_dir = Path(tempfile.mkdtemp())
        
        # Create dummy audio files
        sr = 22050
        duration = 3.0
        for i in range(4):
            audio_data = np.random.randn(int(sr * duration))
            label = 'target' if i % 2 == 0 else 'noise'
            sf.write(temp_dir / f"{label}_{i:04d}.wav", audio_data, sr)
        
        audio_files = list(temp_dir.glob('*.wav'))
        labels = [0, 1, 0, 1]
        
        try:
            # Test dataset creation
            dataset = SonarDataset(audio_files, labels, preprocessor)
            passed1 = len(dataset) == 4
            print_test_result(passed1, f"Dataset creation - length: {len(dataset)}")
            
            # Test dataset item retrieval
            spec, label = dataset[0]
            passed2 = spec.shape == (1, 128, 128) and label in [0, 1]
            print_test_result(passed2, f"Dataset item - spec shape: {spec.shape}, label: {label}")
            
            return passed1 and passed2
        
        finally:
            # Clean up
            for f in temp_dir.glob('*.wav'):
                f.unlink()
            temp_dir.rmdir()
    
    except Exception as e:
        print_test_result(False, f"Error: {e}")
        return False


def test_file_structure():
    """Test file structure"""
    print_test_header("File Structure")
    
    required_files = [
        'model.py',
        'audio_processing.py',
        'xai.py',
        'train.py',
        'app.py',
        'generate_demo_data.py',
        'requirements.txt',
        'README.md',
        'QUICKSTART.md',
        'DRDO_PRESENTATION.md',
        'config.ini',
        'setup.py',
        'LICENSE'
    ]
    
    all_passed = True
    for filename in required_files:
        exists = Path(filename).exists()
        print_test_result(exists, f"{filename}")
        all_passed = all_passed and exists
    
    return all_passed


def test_cuda_availability():
    """Test CUDA availability"""
    print_test_header("CUDA Availability")
    
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        print_test_result(True, f"CUDA available - {device_count} device(s)")
        print(f"  Primary device: {device_name}")
    else:
        print_test_result(True, "CUDA not available (CPU mode)")
        print("  Note: System will run on CPU")
    
    return True


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("  PASSIVE SONAR DETECTION SYSTEM - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("Import Testing", test_imports),
        ("File Structure", test_file_structure),
        ("CUDA Availability", test_cuda_availability),
        ("Model Creation", test_model_creation),
        ("Audio Preprocessing", test_audio_preprocessing),
        ("XAI Methods", test_xai_methods),
        ("Data Generation", test_data_generation),
        ("Training Components", test_training_components)
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n✗ Test '{test_name}' crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*70)
    print("  TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{status:12} - {test_name}")
    
    print("\n" + "-"*70)
    print(f"Results: {passed}/{total} tests passed ({100*passed/total:.1f}%)")
    print("="*70)
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())