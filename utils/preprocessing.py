"""
Preprocessing modules for cleaning noisy neural signals and aligning multimodal datasets.
"""

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from sklearn.preprocessing import StandardScaler, RobustScaler
from typing import Tuple, Dict, List, Optional, Union


class SignalDenoiser(nn.Module):
    """
    Neural network-based denoising layer for cleaning noisy neural signals.
    Uses learnable filters and adaptive noise reduction.
    """
    
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int = 32,
        kernel_size: int = 5,
        use_batchnorm: bool = True
    ):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        
        # Convolutional layers for spatial filtering
        self.conv1 = nn.Conv1d(
            input_channels, 
            hidden_channels, 
            kernel_size=kernel_size,
            padding=kernel_size//2
        )
        self.conv2 = nn.Conv1d(
            hidden_channels,
            input_channels,
            kernel_size=kernel_size,
            padding=kernel_size//2
        )
        
        self.bn1 = nn.BatchNorm1d(hidden_channels) if use_batchnorm else nn.Identity()
        self.bn2 = nn.BatchNorm1d(input_channels) if use_batchnorm else nn.Identity()
        self.activation = nn.ReLU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input signal tensor of shape (batch, channels, time_steps)
        Returns:
            Denoised signal tensor
        """
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        out = self.bn2(out)
        # Residual connection for signal preservation
        return out + residual


class SignalPreprocessor:
    """
    Classical signal preprocessing for initial cleaning before neural processing.
    """
    
    def __init__(
        self,
        sampling_rate: float = 1000.0,
        notch_freq: Optional[float] = 60.0,
        lowcut: Optional[float] = 1.0,
        highcut: Optional[float] = 300.0,
        normalization: str = 'robust'
    ):
        self.sampling_rate = sampling_rate
        self.notch_freq = notch_freq
        self.lowcut = lowcut
        self.highcut = highcut
        
        if normalization == 'robust':
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()
            
    def apply_notch_filter(self, data: np.ndarray) -> np.ndarray:
        """Remove power line noise (e.g., 60 Hz)."""
        if self.notch_freq is None:
            return data
            
        # Design notch filter
        nyquist = self.sampling_rate / 2.0
        freq = self.notch_freq / nyquist
        
        b, a = signal.iirnotch(self.notch_freq, 30, self.sampling_rate)
        return signal.filtfilt(b, a, data, axis=-1)
    
    def apply_bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """Apply bandpass filter to remove frequencies outside of interest."""
        if self.lowcut is None and self.highcut is None:
            return data
            
        nyquist = self.sampling_rate / 2.0
        low = self.lowcut / nyquist if self.lowcut else None
        high = self.highcut / nyquist if self.highcut else None
        
        if low and high:
            b, a = signal.butter(4, [low, high], btype='band')
        elif low:
            b, a = signal.butter(4, low, btype='high')
        elif high:
            b, a = signal.butter(4, high, btype='low')
        else:
            return data
            
        return signal.filtfilt(b, a, data, axis=-1)
    
    def normalize(self, data: np.ndarray, fit: bool = True) -> np.ndarray:
        """Normalize signals using robust scaling."""
        original_shape = data.shape
        data_2d = data.reshape(-1, original_shape[-1])
        
        if fit:
            data_2d = self.scaler.fit_transform(data_2d)
        else:
            data_2d = self.scaler.transform(data_2d)
            
        return data_2d.reshape(original_shape)
    
    def preprocess(self, data: np.ndarray, fit: bool = True) -> np.ndarray:
        """Apply full preprocessing pipeline."""
        data = self.apply_notch_filter(data)
        data = self.apply_bandpass_filter(data)
        data = self.normalize(data, fit=fit)
        return data


class MultimodalAligner:
    """
    Aligns multimodal datasets (e.g., neural signals, behavioral data) with different
    sampling rates and timestamps for sequence modeling.
    """
    
    def __init__(
        self,
        target_sampling_rate: float = 100.0,
        interpolation_method: str = 'linear',
        alignment_strategy: str = 'nearest'
    ):
        self.target_sampling_rate = target_sampling_rate
        self.interpolation_method = interpolation_method
        self.alignment_strategy = alignment_strategy
        self.alignment_offsets: Dict[str, float] = {}
        
    def resample_signal(
        self,
        data: np.ndarray,
        original_rate: float,
        target_rate: Optional[float] = None
    ) -> np.ndarray:
        """Resample signal to target sampling rate."""
        if target_rate is None:
            target_rate = self.target_sampling_rate
            
        if original_rate == target_rate:
            return data
            
        num_samples = int(data.shape[-1] * target_rate / original_rate)
        return signal.resample(data, num_samples, axis=-1)
    
    def align_timestamps(
        self,
        timestamps1: np.ndarray,
        timestamps2: np.ndarray,
        data1: np.ndarray,
        data2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align two datasets with different timestamps.
        Returns aligned data arrays with matching time points.
        """
        # Find common time range
        t_min = max(timestamps1.min(), timestamps2.min())
        t_max = min(timestamps1.max(), timestamps2.max())
        
        # Create unified time grid
        dt = 1.0 / self.target_sampling_rate
        unified_times = np.arange(t_min, t_max + dt, dt)
        
        # Interpolate both datasets to unified grid
        aligned_data1 = np.zeros((data1.shape[0], len(unified_times)))
        aligned_data2 = np.zeros((data2.shape[0], len(unified_times)))
        
        for i in range(data1.shape[0]):
            aligned_data1[i] = np.interp(unified_times, timestamps1, data1[i])
            
        for i in range(data2.shape[0]):
            aligned_data2[i] = np.interp(unified_times, timestamps2, data2[i])
            
        return aligned_data1, aligned_data2
    
    def create_sequences(
        self,
        neural_data: np.ndarray,
        behavior_data: np.ndarray,
        sequence_length: int,
        prediction_horizon: int,
        stride: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for long-horizon sequence modeling.
        
        Args:
            neural_data: Neural signals (channels, time_steps)
            behavior_data: Behavioral data (features, time_steps)
            sequence_length: Length of input sequences
            prediction_horizon: Number of steps to predict ahead
            stride: Stride for sequence creation
            
        Returns:
            X: Input sequences (num_sequences, channels, sequence_length)
            y: Target sequences (num_sequences, features, prediction_horizon)
        """
        assert neural_data.shape[-1] == behavior_data.shape[-1], \
            "Neural and behavior data must have same time dimension"
            
        time_steps = neural_data.shape[-1]
        sequences = []
        targets = []
        
        for i in range(0, time_steps - sequence_length - prediction_horizon + 1, stride):
            seq_input = neural_data[..., i:i+sequence_length]
            seq_target = behavior_data[..., i+sequence_length:i+sequence_length+prediction_horizon]
            
            sequences.append(seq_input)
            targets.append(seq_target)
            
        return np.array(sequences), np.array(targets)


class DataLoader:
    """
    PyTorch DataLoader wrapper for handling neural-behavior datasets.
    """
    
    def __init__(
        self,
        neural_data: np.ndarray,
        behavior_data: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True,
        device: str = 'cpu'
    ):
        self.neural_data = torch.FloatTensor(neural_data).to(device)
        self.behavior_data = torch.FloatTensor(behavior_data).to(device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device
        self.num_samples = neural_data.shape[0]
        self.indices = np.arange(self.num_samples)
        
    def __len__(self) -> int:
        return (self.num_samples + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
            
        for i in range(0, self.num_samples, self.batch_size):
            batch_indices = self.indices[i:i+self.batch_size]
            yield (
                self.neural_data[batch_indices],
                self.behavior_data[batch_indices]
            )

