"""
Audio Preprocessing Utilities for Passive Sonar
Supports multiple spectrogram types and advanced signal processing
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy import signal
import cv2
from pathlib import Path


class AudioPreprocessor:
    """Advanced audio preprocessing for passive sonar signals"""
    
    def __init__(self, 
                 sr=22050,
                 n_fft=2048,
                 hop_length=512,
                 n_mels=128,
                 fmin=20,
                 fmax=8000,
                 target_shape=(128, 128)):
        """
        Initialize audio preprocessor
        
        Args:
            sr: Sample rate
            n_fft: FFT window size
            hop_length: Number of samples between frames
            n_mels: Number of mel bands
            fmin: Minimum frequency
            fmax: Maximum frequency
            target_shape: Target image shape for CNN
        """
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.target_shape = target_shape
    
    def load_audio(self, audio_path, duration=None, offset=0.0):
        """Load audio file"""
        y, sr = librosa.load(audio_path, sr=self.sr, duration=duration, offset=offset)
        return y, sr
    
    def normalize_audio(self, y):
        """Normalize audio signal"""
        return librosa.util.normalize(y)
    
    def apply_bandpass_filter(self, y, lowcut=20, highcut=8000):
        """Apply bandpass filter to remove noise outside target range"""
        nyquist = self.sr / 2
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        return signal.filtfilt(b, a, y)
    
    def compute_mel_spectrogram(self, y):
        """Compute mel-scaled spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax
        )
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def compute_stft_spectrogram(self, y):
        """Compute STFT spectrogram"""
        D = librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude = np.abs(D)
        magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)
        return magnitude_db
    
    def compute_cqt_spectrogram(self, y):
        """Compute Constant-Q Transform spectrogram"""
        C = librosa.cqt(y, sr=self.sr, hop_length=self.hop_length, 
                        fmin=self.fmin, n_bins=self.n_mels)
        C_db = librosa.amplitude_to_db(np.abs(C), ref=np.max)
        return C_db
    
    def compute_chromagram(self, y):
        """Compute chromagram for harmonic content"""
        chroma = librosa.feature.chroma_stft(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return chroma
    
    def resize_spectrogram(self, spectrogram):
        """Resize spectrogram to target shape"""
        return cv2.resize(spectrogram, self.target_shape, interpolation=cv2.INTER_LINEAR)
    
    def preprocess_audio(self, audio_path, apply_filter=True, spectrogram_type='mel'):
        """
        Complete preprocessing pipeline
        
        Args:
            audio_path: Path to audio file
            apply_filter: Whether to apply bandpass filter
            spectrogram_type: Type of spectrogram ('mel', 'stft', 'cqt')
        
        Returns:
            Preprocessed spectrogram ready for CNN input
        """
        # Load audio
        y, sr = self.load_audio(audio_path)
        
        # Normalize
        y = self.normalize_audio(y)
        
        # Apply filter if requested
        if apply_filter:
            y = self.apply_bandpass_filter(y)
        
        # Compute spectrogram based on type
        if spectrogram_type == 'mel':
            spec = self.compute_mel_spectrogram(y)
        elif spectrogram_type == 'stft':
            spec = self.compute_stft_spectrogram(y)
        elif spectrogram_type == 'cqt':
            spec = self.compute_cqt_spectrogram(y)
        else:
            raise ValueError(f"Unknown spectrogram type: {spectrogram_type}")
        
        # Resize to target shape
        spec_resized = self.resize_spectrogram(spec)
        
        # Normalize to [0, 1]
        spec_normalized = (spec_resized - spec_resized.min()) / (spec_resized.max() - spec_resized.min() + 1e-8)
        
        return spec_normalized
    
    def save_spectrogram_image(self, spectrogram, output_path, cmap='viridis'):
        """Save spectrogram as image"""
        plt.figure(figsize=(10, 6))
        plt.imshow(spectrogram, aspect='auto', origin='lower', cmap=cmap)
        plt.colorbar(format='%+2.0f dB')
        plt.title('Spectrogram')
        plt.xlabel('Time')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def extract_features(self, y):
        """Extract additional acoustic features"""
        features = {}
        
        # Zero crossing rate
        features['zcr'] = librosa.feature.zero_crossing_rate(y)[0]
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=y, sr=self.sr
        )[0]
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=y, sr=self.sr
        )[0]
        
        # MFCCs
        features['mfcc'] = librosa.feature.mfcc(
            y=y, sr=self.sr, n_mfcc=13
        )
        
        # RMS energy
        features['rms'] = librosa.feature.rms(y=y)[0]
        
        return features
    
    def denoise_audio(self, y, stationary=True):
        """Apply noise reduction (simple spectral subtraction)"""
        # Compute STFT
        D = librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude, phase = np.abs(D), np.angle(D)
        
        # Estimate noise (first 10% of signal)
        noise_frames = int(magnitude.shape[1] * 0.1)
        noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
        
        # Subtract noise
        magnitude_denoised = np.maximum(magnitude - 0.5 * noise_profile, 0)
        
        # Reconstruct signal
        D_denoised = magnitude_denoised * np.exp(1j * phase)
        y_denoised = librosa.istft(D_denoised, hop_length=self.hop_length)
        
        return y_denoised


def create_synthetic_sonar_data(output_dir, num_samples=100):
    """
    Create synthetic sonar data for testing/demo purposes
    This generates realistic-looking sonar signatures
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preprocessor = AudioPreprocessor()
    
    for i in range(num_samples):
        # Create synthetic signal
        duration = 3.0
        t = np.linspace(0, duration, int(preprocessor.sr * duration))
        
        # Base noise
        noise = np.random.randn(len(t)) * 0.1
        
        # Determine if target or noise
        is_target = i % 2 == 0
        
        if is_target:
            # Add propeller harmonics (50-150 Hz range)
            fundamental = 50 + np.random.rand() * 50
            signal_component = 0
            for harmonic in range(1, 6):
                freq = fundamental * harmonic
                amplitude = 0.5 / harmonic
                signal_component += amplitude * np.sin(2 * np.pi * freq * t)
            
            # Add cavitation noise (broadband around 1-3 kHz)
            cavitation = np.random.randn(len(t)) * 0.2
            cavitation = signal.butter(4, [1000, 3000], btype='band', fs=preprocessor.sr, output='sos')
            cavitation = signal.sosfilt(cavitation, cavitation)
            
            y = noise + signal_component + cavitation * 0.3
            label = "target"
        else:
            # Pure ocean noise with some low frequency components
            y = noise + 0.05 * np.sin(2 * np.pi * 10 * t)
            label = "noise"
        
        # Save audio file
        import soundfile as sf
        audio_path = output_dir / f"{label}_{i:04d}.wav"
        sf.write(audio_path, y, preprocessor.sr)


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = AudioPreprocessor()
    print("AudioPreprocessor initialized successfully")
    print(f"Sample rate: {preprocessor.sr} Hz")
    print(f"FFT size: {preprocessor.n_fft}")
    print(f"Target shape: {preprocessor.target_shape}")