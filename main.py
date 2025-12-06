"""
Main entry point for training and evaluating neural behavior forecasting models.
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path

from models.forecasting_models import create_model
from utils.preprocessing import (
    SignalPreprocessor,
    MultimodalAligner,
    DataLoader as CustomDataLoader
)
from utils.training import TrainingPipeline, set_seed
from utils.evaluation import EvaluationSuite
from torch.utils.data import DataLoader, TensorDataset


def load_config(config_path: str):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_synthetic_data(
    num_samples: int,
    sequence_length: int,
    prediction_horizon: int,
    neural_channels: int,
    behavior_features: int,
    noise_level: float = 0.1
):
    """
    Create synthetic data for demonstration purposes.
    In real use, this would be replaced with actual data loading.
    """
    np.random.seed(42)
    
    # Generate synthetic neural signals with temporal structure
    neural_data = np.random.randn(num_samples, neural_channels, sequence_length)
    neural_data = neural_data + 0.3 * np.sin(np.linspace(0, 4*np.pi, sequence_length))
    
    # Generate behavioral data correlated with neural signals
    # Simple linear mapping with noise
    behavior_data = np.zeros((num_samples, behavior_features, prediction_horizon))
    for i in range(num_samples):
        # Use last time steps of neural data to predict behavior
        neural_features = neural_data[i, :, -10:].mean(axis=1)
        for j in range(prediction_horizon):
            behavior_data[i, :, j] = (
                neural_features[:behavior_features] * 0.5 +
                np.random.randn(behavior_features) * noise_level
            )
    
    # Reshape for sequence format: (batch, seq_len, features)
    neural_data = neural_data.transpose(0, 2, 1)  # (batch, seq_len, channels)
    behavior_data = behavior_data.transpose(0, 2, 1)  # (batch, horizon, features)
    
    return neural_data, behavior_data


def prepare_data_loaders(
    neural_data: np.ndarray,
    behavior_data: np.ndarray,
    train_split: float = 0.8,
    batch_size: int = 32,
    device: str = 'cpu'
):
    """Prepare train and validation data loaders."""
    num_samples = neural_data.shape[0]
    split_idx = int(num_samples * train_split)
    
    # Split data
    train_neural = neural_data[:split_idx]
    train_behavior = behavior_data[:split_idx]
    val_neural = neural_data[split_idx:]
    val_behavior = behavior_data[split_idx:]
    
    # Convert to PyTorch tensors
    train_neural_tensor = torch.FloatTensor(train_neural)
    train_behavior_tensor = torch.FloatTensor(train_behavior)
    val_neural_tensor = torch.FloatTensor(val_neural)
    val_behavior_tensor = torch.FloatTensor(val_behavior)
    
    # Create datasets
    train_dataset = TensorDataset(train_neural_tensor, train_behavior_tensor)
    val_dataset = TensorDataset(val_neural_tensor, val_behavior_tensor)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(
        description='Train neural behavior forecasting models'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'eval', 'both'],
        help='Mode: train, eval, or both'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use (cpu, cuda, or auto)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    # Create output directory
    output_dir = Path(config.get('output_dir', './outputs'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Model configuration
    model_config = config['model']
    model_type = model_config['type']
    model_params = model_config['parameters']
    
    # Data configuration
    data_config = config.get('data', {})
    
    # Create or load data
    if data_config.get('use_synthetic', True):
        print("Generating synthetic data...")
        neural_data, behavior_data = create_synthetic_data(
            num_samples=data_config.get('num_samples', 1000),
            sequence_length=data_config.get('sequence_length', 50),
            prediction_horizon=model_params.get('prediction_horizon', 10),
            neural_channels=model_params['input_dim'],
            behavior_features=model_params['output_dim'],
            noise_level=data_config.get('noise_level', 0.1)
        )
        print(f"Generated {neural_data.shape[0]} samples")
    else:
        # TODO: Implement actual data loading
        raise NotImplementedError("Real data loading not implemented yet")
    
    # Preprocess data if specified
    if config.get('preprocessing', {}).get('enabled', False):
        print("Applying preprocessing...")
        preprocessor = SignalPreprocessor(
            sampling_rate=config['preprocessing'].get('sampling_rate', 1000.0),
            notch_freq=config['preprocessing'].get('notch_freq', 60.0),
            lowcut=config['preprocessing'].get('lowcut', 1.0),
            highcut=config['preprocessing'].get('highcut', 300.0)
        )
        # Reshape for preprocessing: (batch, channels, time)
        neural_shape = neural_data.shape
        neural_2d = neural_data.transpose(0, 2, 1).reshape(-1, neural_shape[1])
        neural_processed = preprocessor.preprocess(neural_2d, fit=True)
        neural_data = neural_processed.reshape(
            neural_shape[0], neural_shape[2], neural_shape[1]
        ).transpose(0, 2, 1)
    
    # Prepare data loaders
    train_loader, val_loader = prepare_data_loaders(
        neural_data,
        behavior_data,
        train_split=config.get('train_split', 0.8),
        batch_size=config.get('batch_size', 32),
        device=device
    )
    
    # Create model
    print(f"\nCreating {model_type} model...")
    model = create_model(model_type, model_params)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Training
    if args.mode in ['train', 'both']:
        print("\n" + "="*60)
        print("TRAINING")
        print("="*60)
        
        training_config = config.get('training', {})
        
        pipeline = TrainingPipeline(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_config,
            device=device,
            output_dir=str(output_dir)
        )
        
        num_epochs = training_config.get('epochs', 100)
        history = pipeline.train(num_epochs)
        print(f"\nTraining completed. Results saved to {output_dir}")
    
    # Evaluation
    if args.mode in ['eval', 'both']:
        print("\n" + "="*60)
        print("EVALUATION")
        print("="*60)
        
        # Load best model if training was done
        checkpoint_path = output_dir / 'best_model.pt'
        if checkpoint_path.exists():
            print(f"Loading best model from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        # Evaluate
        eval_suite = EvaluationSuite()
        metrics, y_true, y_pred = eval_suite.evaluate(
            model,
            val_loader,
            device=device,
            return_predictions=True
        )
        
        # Print metrics
        print("\nEvaluation Metrics:")
        print("-" * 60)
        for metric_name, value in metrics.items():
            if not np.isnan(value):
                print(f"{metric_name:25s}: {value:10.4f}")
        
        # Generate report
        report = eval_suite.generate_evaluation_report(
            metrics,
            save_dir=str(output_dir)
        )
        
        # Create visualizations
        print("\nGenerating visualizations...")
        eval_suite.visualizer.plot_predictions_vs_true(
            y_true,
            y_pred,
            save_path=str(output_dir / 'predictions_vs_true.png'),
            title="Validation Set: Predictions vs True Values"
        )
        
        eval_suite.visualizer.plot_time_series_predictions(
            y_true,
            y_pred,
            sample_idx=0,
            feature_idx=0,
            save_path=str(output_dir / 'time_series_prediction.png'),
            title="Sample Time Series Prediction"
        )
        
        print(f"\nEvaluation complete. Results saved to {output_dir}")


if __name__ == '__main__':
    main()
