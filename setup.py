#!/usr/bin/env python3
"""
Setup and Installation Script
Automated setup for the Passive Sonar Detection System
"""

import subprocess
import sys
import os
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def print_step(step_num, text):
    """Print step information"""
    print(f"[{step_num}] {text}")


def run_command(command, description):
    """Run a shell command and handle errors"""
    print(f"Running: {description}...")
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            check=True, 
            capture_output=True, 
            text=True
        )
        print("✓ Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is sufficient"""
    print_step(1, "Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"✗ Python 3.8+ required, but found {version.major}.{version.minor}.{version.micro}")
        return False


def create_directories():
    """Create necessary directories"""
    print_step(2, "Creating directory structure...")
    directories = [
        'checkpoints',
        'demo_data',
        'outputs',
        'outputs/predictions',
        'outputs/explanations'
    ]
    
    for dir_name in directories:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")
    return True


def install_dependencies():
    """Install Python dependencies"""
    print_step(3, "Installing dependencies...")
    print("This may take several minutes...")
    
    # Upgrade pip first
    run_command(
        f"{sys.executable} -m pip install --upgrade pip",
        "Upgrading pip"
    )
    
    # Install requirements
    return run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing packages from requirements.txt"
    )


def generate_demo_data():
    """Generate demo dataset"""
    print_step(4, "Generating demo dataset...")
    print("This will create 200 synthetic sonar samples...")
    
    return run_command(
        f"{sys.executable} generate_demo_data.py",
        "Generating synthetic sonar data"
    )


def test_imports():
    """Test if all imports work"""
    print_step(5, "Testing imports...")
    
    required_modules = [
        'torch',
        'librosa',
        'streamlit',
        'numpy',
        'matplotlib',
        'scipy',
        'PIL',
        'cv2'
    ]
    
    failed = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ✗ {module} - FAILED")
            failed.append(module)
    
    if failed:
        print(f"\n✗ Failed to import: {', '.join(failed)}")
        return False
    else:
        print("✓ All imports successful")
        return True


def create_sample_script():
    """Create a sample usage script"""
    print_step(6, "Creating sample usage script...")
    
    script_content = '''#!/usr/bin/env python3
"""
Sample Usage Script
Quick example of using the sonar detection system
"""

import torch
from model import create_model
from audio_processing import AudioPreprocessor
from xai import get_explanation

def main():
    print("Passive Sonar Detection - Sample Usage")
    print("="*50)
    
    # Create model
    print("\\n1. Loading model...")
    model = create_model()
    print("   ✓ Model created")
    
    # Create preprocessor
    print("\\n2. Creating preprocessor...")
    preprocessor = AudioPreprocessor()
    print("   ✓ Preprocessor ready")
    
    # Example usage
    print("\\n3. Example usage:")
    print("   To analyze an audio file:")
    print("   ")
    print("   # Preprocess audio")
    print("   spec = preprocessor.preprocess_audio('demo_data/target_0001.wav')")
    print("   ")
    print("   # Prepare input")
    print("   input_tensor = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0)")
    print("   ")
    print("   # Get prediction")
    print("   with torch.no_grad():")
    print("       output = model(input_tensor)")
    print("       prediction = output.argmax(dim=1).item()")
    print("   ")
    print("   # Get explanation")
    print("   explanation = get_explanation(model, input_tensor, spec)")
    print("   ")
    
    print("\\n4. To use the web interface:")
    print("   streamlit run app.py")
    print("\\n✓ Setup complete!")

if __name__ == "__main__":
    main()
'''
    
    with open('sample_usage.py', 'w') as f:
        f.write(script_content)
    
    print("✓ Sample script created: sample_usage.py")
    return True


def print_summary():
    """Print installation summary"""
    print_header("INSTALLATION COMPLETE!")
    
    print("📁 Project Structure:")
    print("   passive_sonar_detection/")
    print("   ├── model.py                 (CNN architecture)")
    print("   ├── audio_processing.py      (Audio preprocessing)")
    print("   ├── xai.py                   (Explainable AI)")
    print("   ├── train.py                 (Training script)")
    print("   ├── app.py                   (Web interface)")
    print("   ├── generate_demo_data.py    (Data generator)")
    print("   ├── sample_usage.py          (Usage example)")
    print("   ├── checkpoints/             (Model checkpoints)")
    print("   ├── demo_data/               (Demo dataset)")
    print("   └── outputs/                 (Generated outputs)")
    
    print("\n🚀 Quick Start:")
    print("   1. Launch web app:    streamlit run app.py")
    print("   2. Generate data:     python generate_demo_data.py")
    print("   3. Train model:       python train.py")
    print("   4. Sample usage:      python sample_usage.py")
    
    print("\n📚 Documentation:")
    print("   - README.md              (Full documentation)")
    print("   - QUICKSTART.md          (Quick start guide)")
    print("   - DRDO_PRESENTATION.md   (Technical presentation)")
    
    print("\n💡 Tips:")
    print("   - Check demo_data/ for sample audio files")
    print("   - Try different XAI methods in the web app")
    print("   - Review code comments for implementation details")
    
    print("\n✅ System is ready to use!")
    print("\nTo start the web interface, run:")
    print("   streamlit run app.py")
    print()


def main():
    """Main setup function"""
    print_header("PASSIVE SONAR DETECTION SYSTEM - SETUP")
    print("Automated installation and configuration")
    
    # Change to script directory
    os.chdir(Path(__file__).parent)
    
    steps = [
        ("Python Version Check", check_python_version),
        ("Directory Creation", create_directories),
        ("Dependency Installation", install_dependencies),
        ("Demo Data Generation", generate_demo_data),
        ("Import Testing", test_imports),
        ("Sample Script Creation", create_sample_script)
    ]
    
    success = True
    for step_name, step_func in steps:
        if not step_func():
            print(f"\n⚠️  Warning: {step_name} failed")
            print("You may need to resolve this manually.")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("\nSetup aborted.")
                sys.exit(1)
            success = False
    
    if success:
        print_summary()
        print("🎉 Setup completed successfully!")
    else:
        print("\n⚠️  Setup completed with warnings.")
        print("Please review the error messages above.")
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Setup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)