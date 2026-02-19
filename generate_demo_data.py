"""
Demo Data Generator
Creates synthetic passive sonar data for demonstration purposes
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from scipy import signal
from tqdm import tqdm


class SonarSignalGenerator:
    """Generate realistic synthetic sonar signals"""
    
    def __init__(self, sr=22050, duration=3.0):
        self.sr = sr
        self.duration = duration
        self.n_samples = int(sr * duration)
        self.t = np.linspace(0, duration, self.n_samples)
    
    def generate_ocean_noise(self):
        """Generate realistic ocean ambient noise"""
        # White noise base
        noise = np.random.randn(self.n_samples) * 0.05
        
        # Add low frequency components (< 100 Hz)
        for freq in [5, 10, 15, 20, 30]:
            amplitude = 0.02 * np.random.rand()
            noise += amplitude * np.sin(2 * np.pi * freq * self.t + np.random.rand() * 2 * np.pi)
        
        # Add wave motion (1-5 Hz)
        wave_freq = 1 + np.random.rand() * 4
        noise += 0.03 * np.sin(2 * np.pi * wave_freq * self.t)
        
        # Pink noise filtering (more realistic for ocean)
        b, a = signal.butter(4, 1000, btype='low', fs=self.sr)
        noise = signal.filtfilt(b, a, noise)
        
        return noise
    
    def generate_propeller_signature(self, blade_count=None):
        """Generate ship propeller signature"""
        if blade_count is None:
            blade_count = np.random.choice([3, 4, 5, 6])  # Common blade counts
        
        # Fundamental frequency (shaft rotation rate)
        # Typical range: 2-8 Hz for large vessels, 10-30 Hz for small vessels
        vessel_type = np.random.choice(['large', 'medium', 'small'])
        
        if vessel_type == 'large':
            shaft_rate = 2 + np.random.rand() * 6  # 2-8 Hz
            base_amplitude = 0.3
        elif vessel_type == 'medium':
            shaft_rate = 5 + np.random.rand() * 10  # 5-15 Hz
            base_amplitude = 0.25
        else:
            shaft_rate = 10 + np.random.rand() * 20  # 10-30 Hz
            base_amplitude = 0.2
        
        signal_out = np.zeros(self.n_samples)
        
        # Blade rate frequency (primary signature)
        blade_rate = shaft_rate * blade_count
        
        # Add harmonics of blade rate
        for harmonic in range(1, 8):
            freq = blade_rate * harmonic
            if freq > 500:  # Limit to realistic frequencies
                break
            amplitude = base_amplitude / harmonic
            # Add slight frequency modulation (Doppler effect)
            phase = 2 * np.pi * freq * self.t + 0.1 * np.sin(2 * np.pi * 0.5 * self.t)
            signal_out += amplitude * np.sin(phase)
        
        # Add shaft harmonics (lower amplitude)
        for harmonic in range(1, 4):
            freq = shaft_rate * harmonic
            amplitude = base_amplitude * 0.3 / harmonic
            signal_out += amplitude * np.sin(2 * np.pi * freq * self.t)
        
        return signal_out
    
    def generate_cavitation_noise(self):
        """Generate propeller cavitation noise (broadband)"""
        # Cavitation typically occurs in 500 Hz - 10 kHz range
        noise = np.random.randn(self.n_samples) * 0.15
        
        # Bandpass filter for cavitation range
        sos = signal.butter(4, [500, 5000], btype='band', fs=self.sr, output='sos')
        cavitation = signal.sosfilt(sos, noise)
        
        # Add time-varying amplitude (pulsating cavitation)
        modulation = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * self.t)
        cavitation = cavitation * modulation
        
        return cavitation * 0.3
    
    def generate_machinery_noise(self):
        """Generate machinery noise (engines, pumps)"""
        noise = np.zeros(self.n_samples)
        
        # Typical machinery frequencies
        machinery_freqs = [60, 120, 180, 240]  # Related to 60 Hz power
        
        for freq in machinery_freqs:
            if freq > self.sr / 2:
                break
            amplitude = 0.1 / (freq / 60)  # Decrease with frequency
            noise += amplitude * np.sin(2 * np.pi * freq * self.t)
        
        # Add broadband component
        broadband = np.random.randn(self.n_samples) * 0.05
        sos = signal.butter(4, [100, 2000], btype='band', fs=self.sr, output='sos')
        broadband = signal.sosfilt(sos, broadband)
        noise += broadband
        
        return noise * 0.2
    
    def generate_submarine_signature(self):
        """Generate submarine acoustic signature (quieter, different characteristics)"""
        # Submarines are quieter and have different frequency profiles
        signal_out = np.zeros(self.n_samples)
        
        # Low frequency propulsion (quieter propeller)
        prop_freq = 5 + np.random.rand() * 10
        for harmonic in range(1, 5):
            freq = prop_freq * harmonic
            amplitude = 0.1 / harmonic
            signal_out += amplitude * np.sin(2 * np.pi * freq * self.t)
        
        # Machinery noise (reduced)
        signal_out += self.generate_machinery_noise() * 0.3
        
        # Flow noise (hydrodynamic)
        flow_noise = np.random.randn(self.n_samples) * 0.05
        sos = signal.butter(4, [50, 500], btype='band', fs=self.sr, output='sos')
        flow_noise = signal.sosfilt(sos, flow_noise)
        signal_out += flow_noise
        
        return signal_out * 0.5
    
    def generate_target_signal(self, target_type='surface'):
        """Generate complete target signal"""
        # Base ocean noise
        signal_out = self.generate_ocean_noise()
        
        if target_type == 'surface':
            # Surface vessel
            signal_out += self.generate_propeller_signature()
            if np.random.rand() > 0.5:
                signal_out += self.generate_cavitation_noise()
            signal_out += self.generate_machinery_noise()
        
        elif target_type == 'submarine':
            # Submarine
            signal_out += self.generate_submarine_signature()
        
        # Normalize
        signal_out = signal_out / np.abs(signal_out).max() * 0.8
        
        return signal_out
    
    def generate_noise_only(self):
        """Generate pure ocean noise (no target)"""
        signal_out = self.generate_ocean_noise()
        
        # Add some random biological sounds
        if np.random.rand() > 0.5:
            # Add dolphin clicks or whale sounds (simplified)
            for _ in range(np.random.randint(3, 10)):
                click_time = np.random.rand() * self.duration
                click_idx = int(click_time * self.sr)
                if click_idx < self.n_samples - 1000:
                    click = np.exp(-np.arange(1000) / 100) * np.sin(2 * np.pi * 5000 * np.arange(1000) / self.sr)
                    signal_out[click_idx:click_idx+1000] += click * 0.1
        
        # Normalize
        signal_out = signal_out / np.abs(signal_out).max() * 0.8
        
        return signal_out


def generate_demo_dataset(output_dir, n_samples=200):
    """
    Generate demo dataset
    
    Args:
        output_dir: Output directory
        n_samples: Total number of samples to generate
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator = SonarSignalGenerator()
    
    print(f"Generating {n_samples} demo samples...")
    print(f"Output directory: {output_dir}")
    
    n_target = n_samples // 2
    n_noise = n_samples - n_target
    
    # Generate target samples
    print("\nGenerating target signals...")
    for i in tqdm(range(n_target)):
        target_type = np.random.choice(['surface', 'submarine'], p=[0.7, 0.3])
        signal_data = generator.generate_target_signal(target_type)
        
        filename = output_dir / f"target_{i:04d}_{target_type}.wav"
        sf.write(filename, signal_data, generator.sr)
    
    # Generate noise samples
    print("\nGenerating noise signals...")
    for i in tqdm(range(n_noise)):
        signal_data = generator.generate_noise_only()
        
        filename = output_dir / f"noise_{i:04d}.wav"
        sf.write(filename, signal_data, generator.sr)
    
    print(f"\n✓ Dataset generation complete!")
    print(f"  - Target samples: {n_target}")
    print(f"  - Noise samples: {n_noise}")
    print(f"  - Total samples: {n_samples}")
    
    # Generate metadata
    metadata = {
        'total_samples': n_samples,
        'target_samples': n_target,
        'noise_samples': n_noise,
        'sample_rate': generator.sr,
        'duration': generator.duration,
        'description': 'Synthetic passive sonar data for demonstration'
    }
    
    import json
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n📊 Metadata saved to {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    # Generate demo dataset
    generate_demo_dataset('demo_data', n_samples=200)