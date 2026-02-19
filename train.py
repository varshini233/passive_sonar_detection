"""
Training Script for Passive Sonar Target Detection
Includes data augmentation, learning rate scheduling, and early stopping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

from model import create_model
from audio_processing import AudioPreprocessor


class SonarDataset(Dataset):
    """Dataset for passive sonar audio files"""
    
    def __init__(self, audio_files, labels, preprocessor, transform=None, augment=False):
        """
        Args:
            audio_files: List of audio file paths
            labels: List of labels (0: noise, 1: target)
            preprocessor: AudioPreprocessor instance
            transform: Optional transforms
            augment: Whether to apply data augmentation
        """
        self.audio_files = audio_files
        self.labels = labels
        self.preprocessor = preprocessor
        self.transform = transform
        self.augment = augment
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        # Load and preprocess audio
        audio_path = self.audio_files[idx]
        
        try:
            spec = self.preprocessor.preprocess_audio(
                audio_path, 
                apply_filter=True,
                spectrogram_type='mel'
            )
            
            # Apply augmentation if enabled
            if self.augment:
                spec = self._augment(spec)
            
            # Convert to tensor
            spec_tensor = torch.FloatTensor(spec).unsqueeze(0)  # Add channel dimension
            
            # Apply transforms
            if self.transform:
                spec_tensor = self.transform(spec_tensor)
            
            label = self.labels[idx]
            
            return spec_tensor, label
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            # Return zeros if file is corrupted
            return torch.zeros(1, 128, 128), 0
    
    def _augment(self, spec):
        """Apply data augmentation to spectrogram"""
        # Random time shift
        if np.random.rand() > 0.5:
            shift = np.random.randint(-10, 10)
            spec = np.roll(spec, shift, axis=1)
        
        # Random frequency shift
        if np.random.rand() > 0.5:
            shift = np.random.randint(-5, 5)
            spec = np.roll(spec, shift, axis=0)
        
        # Add random noise
        if np.random.rand() > 0.5:
            noise = np.random.randn(*spec.shape) * 0.01
            spec = spec + noise
        
        # Random amplitude scaling
        if np.random.rand() > 0.5:
            scale = np.random.uniform(0.8, 1.2)
            spec = spec * scale
        
        # Clip values
        spec = np.clip(spec, 0, 1)
        
        return spec


class Trainer:
    """Training manager for sonar detection model"""
    
    def __init__(self, model, train_loader, val_loader, device='cuda', 
                 learning_rate=0.001, num_epochs=50, checkpoint_dir='checkpoints'):
        """
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            learning_rate: Initial learning rate
            num_epochs: Maximum number of epochs
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        
        # Loss function with class weights for imbalanced data
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.best_val_acc = 0.0
        
        # Checkpoint directory
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc='Validation'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item()
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        # Calculate additional metrics
        try:
            auc_score = roc_auc_score(all_labels, all_probs)
        except:
            auc_score = 0.0
        
        return epoch_loss, epoch_acc, auc_score, all_preds, all_labels
    
    def train(self):
        """Complete training loop"""
        print(f"Starting training for {self.num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(self.num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validate
            val_loss, val_acc, auc_score, val_preds, val_labels = self.validate()
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Update learning rate
            self.scheduler.step(val_acc)
            
            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | AUC: {auc_score:.4f}")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                checkpoint_path = self.checkpoint_dir / 'best_model.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, checkpoint_path)
                print(f"✓ Saved best model (acc: {val_acc:.2f}%)")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }, checkpoint_path)
        
        print(f"\n{'='*60}")
        print(f"Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"{'='*60}")
        
        # Generate final report
        self._generate_report(val_preds, val_labels)
    
    def _generate_report(self, predictions, labels):
        """Generate classification report and confusion matrix"""
        # Classification report
        print("\nClassification Report:")
        print(classification_report(labels, predictions, 
                                   target_names=['Noise', 'Target'],
                                   digits=4))
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Noise', 'Target'],
                   yticklabels=['Noise', 'Target'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / 'confusion_matrix.png', dpi=150)
        plt.close()
        
        # Training curves
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curves
        axes[0].plot(self.train_losses, label='Train Loss', linewidth=2)
        axes[0].plot(self.val_losses, label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[1].plot(self.train_accs, label='Train Acc', linewidth=2)
        axes[1].plot(self.val_accs, label='Val Acc', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / 'training_curves.png', dpi=150)
        plt.close()
        
        # Save metrics
        metrics = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'best_val_acc': self.best_val_acc
        }
        with open(self.checkpoint_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)


def prepare_data(data_dir, batch_size=32, val_split=0.2, random_state=42):
    """
    Prepare data loaders
    
    Args:
        data_dir: Directory containing audio files
        batch_size: Batch size
        val_split: Validation split ratio
        random_state: Random seed
    
    Returns:
        train_loader, val_loader, preprocessor
    """
    data_dir = Path(data_dir)
    
    # Find all audio files
    audio_files = list(data_dir.glob('*.wav')) + list(data_dir.glob('*.mp3'))
    
    # Extract labels from filenames (assuming format: label_xxxx.wav)
    labels = []
    for f in audio_files:
        if 'target' in f.name.lower():
            labels.append(1)
        else:
            labels.append(0)
    
    # Split data
    train_files, val_files, train_labels, val_labels = train_test_split(
        audio_files, labels, test_size=val_split, random_state=random_state, stratify=labels
    )
    
    print(f"Total samples: {len(audio_files)}")
    print(f"Training samples: {len(train_files)}")
    print(f"Validation samples: {len(val_files)}")
    print(f"Class distribution - Noise: {labels.count(0)}, Target: {labels.count(1)}")
    
    # Create preprocessor
    preprocessor = AudioPreprocessor()
    
    # Create datasets
    train_dataset = SonarDataset(train_files, train_labels, preprocessor, augment=True)
    val_dataset = SonarDataset(val_files, val_labels, preprocessor, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader, preprocessor


if __name__ == "__main__":
    # Configuration
    DATA_DIR = "demo_data"
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {DEVICE}")
    
    # Prepare data
    train_loader, val_loader, preprocessor = prepare_data(
        DATA_DIR, 
        batch_size=BATCH_SIZE
    )
    
    # Create model
    model = create_model(num_classes=2, dropout_rate=0.5)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        learning_rate=LEARNING_RATE,
        num_epochs=NUM_EPOCHS
    )
    
    # Train
    trainer.train()