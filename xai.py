"""
Explainable AI Module for Passive Sonar Target Detection
Implements multiple XAI techniques: Grad-CAM, Grad-CAM++, Score-CAM
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns


class GradCAM:
    """Gradient-weighted Class Activation Mapping"""
    
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM
        
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients from (e.g., model.layer4)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Input image tensor [1, C, H, W]
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            cam: Normalized CAM heatmap
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        class_score = output[0, target_class]
        class_score.backward()
        
        # Get activations and gradients
        activations = self.activations[0]  # [C, H, W]
        gradients = self.gradients[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        
        # Weighted combination of activations
        cam = (weights * activations).sum(dim=0)  # [H, W]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class


class GradCAMPlusPlus:
    """Improved Grad-CAM with pixel-wise weighting"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """Generate Grad-CAM++ heatmap"""
        self.model.eval()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        activations = self.activations[0]  # [C, H, W]
        gradients = self.gradients[0]  # [C, H, W]
        
        # Compute alpha (pixel-wise weights)
        numerator = gradients.pow(2)
        denominator = 2 * gradients.pow(2) + \
                     (activations * gradients.pow(3)).sum(dim=(1, 2), keepdim=True)
        denominator = torch.where(denominator != 0, denominator, torch.ones_like(denominator))
        alpha = numerator / denominator
        
        # Weighted combination
        weights = (alpha * F.relu(gradients)).sum(dim=(1, 2), keepdim=True)
        cam = (weights * activations).sum(dim=0)
        
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class


class LayerCAM:
    """Layer-wise Class Activation Mapping"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """Generate Layer-CAM heatmap"""
        self.model.eval()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        activations = self.activations[0]  # [C, H, W]
        gradients = self.gradients[0]  # [C, H, W]
        
        # Element-wise multiplication and spatial pooling
        cam = F.relu((gradients * activations).sum(dim=0))
        
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class


class XAIVisualizer:
    """Visualization utilities for XAI explanations"""
    
    @staticmethod
    def overlay_heatmap(original_img, cam, alpha=0.5, colormap='jet'):
        """
        Overlay CAM heatmap on original image
        
        Args:
            original_img: Original image [H, W] or [H, W, C]
            cam: CAM heatmap [H, W]
            alpha: Overlay transparency
            colormap: Matplotlib colormap name
        
        Returns:
            overlaid: Overlaid image
        """
        # Resize CAM to match original image
        h, w = original_img.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Apply colormap
        colormap_func = cm.get_cmap(colormap)
        heatmap = colormap_func(cam_resized)[:, :, :3]  # RGB
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Ensure original image is in right format
        if len(original_img.shape) == 2:
            original_img = np.stack([original_img] * 3, axis=-1)
        
        # Normalize original image to [0, 255]
        if original_img.max() <= 1.0:
            original_img = (original_img * 255).astype(np.uint8)
        
        # Overlay
        overlaid = cv2.addWeighted(original_img, 1-alpha, heatmap, alpha, 0)
        
        return overlaid
    
    @staticmethod
    def create_explanation_figure(original_img, cam, prediction, confidence, 
                                  freq_analysis=None, save_path=None):
        """
        Create comprehensive explanation figure
        
        Args:
            original_img: Original spectrogram
            cam: CAM heatmap
            prediction: Predicted class name
            confidence: Prediction confidence
            freq_analysis: Dictionary with frequency analysis
            save_path: Path to save figure
        """
        if freq_analysis is not None:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            axes = axes.reshape(1, -1)
        
        # Original spectrogram
        ax = axes.flat[0] if freq_analysis is not None else axes[0, 0]
        im1 = ax.imshow(original_img, aspect='auto', origin='lower', cmap='viridis')
        ax.set_title('Original Spectrogram', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Frame')
        ax.set_ylabel('Frequency Bin')
        plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
        
        # CAM heatmap
        ax = axes.flat[1] if freq_analysis is not None else axes[0, 1]
        im2 = ax.imshow(cam, aspect='auto', origin='lower', cmap='jet')
        ax.set_title(f'Grad-CAM Explanation\n(Important Regions)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Frame')
        ax.set_ylabel('Frequency Bin')
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
        
        # Overlay
        ax = axes.flat[2] if freq_analysis is not None else axes[0, 2]
        overlaid = XAIVisualizer.overlay_heatmap(original_img, cam, alpha=0.4)
        ax.imshow(overlaid, aspect='auto', origin='lower')
        ax.set_title(f'Prediction: {prediction}\nConfidence: {confidence:.2%}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Frame')
        ax.set_ylabel('Frequency Bin')
        
        # Frequency analysis (if provided)
        if freq_analysis is not None:
            ax = axes.flat[3]
            freq_importance = freq_analysis.get('freq_importance', [])
            freq_bins = freq_analysis.get('freq_bins', range(len(freq_importance)))
            
            ax.bar(freq_bins, freq_importance, color='steelblue', alpha=0.7)
            ax.set_title('Frequency Band Importance', fontsize=12, fontweight='bold')
            ax.set_xlabel('Frequency Bin')
            ax.set_ylabel('Importance Score')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def analyze_frequency_importance(cam, original_img, n_bins=10):
        """
        Analyze which frequency bands are most important
        
        Args:
            cam: CAM heatmap
            original_img: Original spectrogram
            n_bins: Number of frequency bins to analyze
        
        Returns:
            Dictionary with frequency analysis
        """
        h, w = cam.shape
        bin_height = h // n_bins
        
        freq_importance = []
        for i in range(n_bins):
            start_idx = i * bin_height
            end_idx = min((i + 1) * bin_height, h)
            bin_importance = cam[start_idx:end_idx, :].mean()
            freq_importance.append(bin_importance)
        
        return {
            'freq_importance': freq_importance,
            'freq_bins': list(range(n_bins)),
            'n_bins': n_bins
        }
    
    @staticmethod
    def create_temporal_analysis(cam, window_size=10):
        """
        Analyze temporal importance (which time windows are important)
        
        Args:
            cam: CAM heatmap
            window_size: Size of temporal windows
        
        Returns:
            Temporal importance scores
        """
        h, w = cam.shape
        n_windows = w // window_size
        
        temporal_importance = []
        for i in range(n_windows):
            start_idx = i * window_size
            end_idx = min((i + 1) * window_size, w)
            window_importance = cam[:, start_idx:end_idx].mean()
            temporal_importance.append(window_importance)
        
        return temporal_importance


def get_explanation(model, input_tensor, original_img, method='gradcam', target_layer=None):
    """
    Get complete explanation for a prediction
    
    Args:
        model: Trained model
        input_tensor: Input tensor
        original_img: Original spectrogram image
        method: XAI method ('gradcam', 'gradcam++', 'layercam')
        target_layer: Target layer for CAM
    
    Returns:
        Dictionary with explanation results
    """
    if target_layer is None:
        target_layer = model.layer4
    
    # Choose XAI method
    if method == 'gradcam':
        explainer = GradCAM(model, target_layer)
    elif method == 'gradcam++':
        explainer = GradCAMPlusPlus(model, target_layer)
    elif method == 'layercam':
        explainer = LayerCAM(model, target_layer)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Generate CAM
    cam, target_class = explainer.generate_cam(input_tensor)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        confidence = probabilities[target_class].item()
    
    # Analyze frequency importance
    freq_analysis = XAIVisualizer.analyze_frequency_importance(cam, original_img)
    
    # Analyze temporal importance
    temporal_analysis = XAIVisualizer.create_temporal_analysis(cam)
    
    return {
        'cam': cam,
        'target_class': target_class,
        'confidence': confidence,
        'probabilities': probabilities.cpu().numpy(),
        'freq_analysis': freq_analysis,
        'temporal_analysis': temporal_analysis
    }


if __name__ == "__main__":
    print("XAI module loaded successfully")
    print("Available methods: Grad-CAM, Grad-CAM++, Layer-CAM")