"""
Example usage script demonstrating how to use the Neural Behavior Forecasting Pipeline.
"""

import numpy as np
import torch
from pathlib import Path

from models import create_model
from utils.preprocessing import SignalPreprocessor, MultimodalAligner
from utils.training import TrainingPipeline, set_seed
from utils.evaluation import EvaluationSuite
from torch.utils.data import DataLoader, TensorDataset


def example_basic_usage():
    """Example of basic model training and evaluation."""
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Generate synthetic data
    print("Generating synthetic data...")
    num_samples = 500
    sequence_length = 50
    prediction_horizon = 10
    neural_channels = 16
    behavior_features = 3
    
    # Create synthetic neural signals
    neural_data = np.random.randn(num_samples, neural_channels, sequence_length)
    neural_data = neural_data + 0.3 * np.sin(np.linspace(0, 4*np.pi, sequence_length))
    
    # Create behavioral data correlated with neural signals
    behavior_data = np.zeros((num_samples, behavior_features, prediction_horizon))
    for i in range(num_samples):
        neural_features = neural_data[i, :, -10:].mean(axis=1)
        for j in range(prediction_horizon):
            behavior_data[i, :, j] = (
                neural_features[:behavior_features] * 0.5 +
                np.random.randn(behavior_features) * 0.1
            )
    
    # Reshape for model: (batch, seq_len, features)
    neural_data = neural_data.transpose(0, 2, 1)  # (batch, seq_len, channels)
    behavior_data = behavior_data.transpose(0, 2, 1)  # (batch, horizon, features)
    
    # Split into train/val
    split_idx = int(num_samples * 0.8)
    train_neural = torch.FloatTensor(neural_data[:split_idx])
    train_behavior = torch.FloatTensor(behavior_data[:split_idx])
    val_neural = torch.FloatTensor(neural_data[split_idx:])
    val_behavior = torch.FloatTensor(behavior_data[split_idx:])
    
    # Create data loaders
    train_dataset = TensorDataset(train_neural, train_behavior)
    val_dataset = TensorDataset(val_neural, val_behavior)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Create model
    print("\nCreating LSTM model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_config = {
        'input_dim': neural_channels,
        'hidden_dim': 32,
        'output_dim': behavior_features,
        'num_layers': 2,
        'dropout': 0.1,
        'prediction_horizon': prediction_horizon
    }
    model = create_model('lstm', model_config).to(device)
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Training configuration
    training_config = {
        'epochs': 50,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'loss_function': 'mse',
        'use_early_stopping': True,
        'early_stopping_patience': 5
    }
    
    # Create training pipeline
    output_dir = Path('./outputs/example')
    pipeline = TrainingPipeline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        output_dir=str(output_dir)
    )
    
    # Train
    print("\nTraining model...")
    history = pipeline.train(num_epochs=50)
    
    # Evaluate
    print("\nEvaluating model...")
    eval_suite = EvaluationSuite()
    metrics = eval_suite.evaluate(model, val_loader, device=device)
    
    print("\nEvaluation Results:")
    print("-" * 50)
    for metric_name, value in metrics.items():
        if not np.isnan(value):
            print(f"{metric_name:25s}: {value:10.4f}")
    
    print(f"\nResults saved to {output_dir}")


def example_preprocessing():
    """Example of signal preprocessing."""
    
    print("\n" + "="*60)
    print("Preprocessing Example")
    print("="*60)
    
    # Generate noisy neural signal
    sampling_rate = 1000.0
    duration = 10.0  # seconds
    time = np.linspace(0, duration, int(sampling_rate * duration))
    
    # Clean signal with noise
    clean_signal = np.sin(2 * np.pi * 10 * time)  # 10 Hz signal
    noise = np.random.randn(len(time)) * 0.5
    power_line_noise = 0.3 * np.sin(2 * np.pi * 60 * time)  # 60 Hz interference
    
    noisy_signal = clean_signal + noise + power_line_noise
    
    print(f"Original signal shape: {noisy_signal.shape}")
    
    # Create preprocessor
    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate,
        notch_freq=60.0,  # Remove 60 Hz noise
        lowcut=1.0,       # High-pass filter
        highcut=50.0,     # Low-pass filter
        normalization='robust'
    )
    
    # Preprocess signal
    # Reshape for preprocessing (expects 2D: channels x time)
    signal_2d = noisy_signal.reshape(1, -1)
    processed_signal = preprocessor.preprocess(signal_2d, fit=True)
    
    print(f"Processed signal shape: {processed_signal.shape}")
    print("Preprocessing complete!")


if __name__ == '__main__':
    print("="*60)
    print("Neural Behavior Forecasting Pipeline - Example Usage")
    print("="*60)
    
    # Run basic usage example
    example_basic_usage()
    
    # Run preprocessing example
    example_preprocessing()
    
    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)

