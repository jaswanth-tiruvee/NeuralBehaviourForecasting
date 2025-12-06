"""
Deep recurrent models for forecasting behavioral patterns from neural signals.
Includes LSTM, GRU, and temporal encoding modules for long-horizon sequence modeling.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict
import math


class TemporalAttention(nn.Module):
    """
    Temporal attention mechanism for focusing on relevant time steps
    in long-horizon sequence modeling.
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (batch, seq_len, hidden_dim)
            mask: Optional attention mask
        Returns:
            Output tensor and attention weights
        """
        batch_size, seq_len, _ = x.shape
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_dim
        )
        
        output = self.out(attn_output)
        return output, attn_weights.mean(dim=1)


class TemporalEncoder(nn.Module):
    """
    Temporal encoding module with position embeddings and attention.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_attention: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_attention = use_attention
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        # Temporal attention
        if use_attention:
            self.attention = TemporalAttention(hidden_dim)
        
        # Feed-forward layers
        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout)
            ) for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, input_dim)
        Returns:
            Encoded tensor (batch, seq_len, hidden_dim)
        """
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        
        if self.use_attention:
            x, _ = self.attention(x)
        
        for ff in self.ff_layers:
            x = x + ff(x)  # Residual connection
            
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:seq_len, :].transpose(0, 1)
        return x


class LSTMForecaster(nn.Module):
    """
    LSTM-based forecaster mapping neural signals to behavioral patterns.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        prediction_horizon: int = 10
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        
        # Output projection for multi-step forecasting
        self.output_proj = nn.Sequential(
            nn.Linear(lstm_output_dim, lstm_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim // 2, output_dim * prediction_horizon)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input neural signals (batch, seq_len, input_dim)
        Returns:
            Predicted behavior (batch, prediction_horizon, output_dim)
        """
        lstm_out, _ = self.lstm(x)
        # Use last time step for forecasting
        last_hidden = lstm_out[:, -1, :]
        
        # Project to prediction horizon
        output = self.output_proj(last_hidden)
        output = output.view(-1, self.prediction_horizon, self.output_dim)
        
        return output


class GRUForecaster(nn.Module):
    """
    GRU-based forecaster with similar architecture to LSTM version.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        prediction_horizon: int = 10
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_output_dim = hidden_dim * (2 if bidirectional else 1)
        
        self.output_proj = nn.Sequential(
            nn.Linear(gru_output_dim, gru_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gru_output_dim // 2, output_dim * prediction_horizon)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input neural signals (batch, seq_len, input_dim)
        Returns:
            Predicted behavior (batch, prediction_horizon, output_dim)
        """
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        
        output = self.output_proj(last_hidden)
        output = output.view(-1, self.prediction_horizon, self.output_dim)
        
        return output


class HybridForecaster(nn.Module):
    """
    Hybrid model combining temporal encoding with recurrent layers
    for enhanced long-horizon forecasting.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_encoder_layers: int = 2,
        num_lstm_layers: int = 1,
        dropout: float = 0.1,
        use_attention: bool = True,
        prediction_horizon: int = 10
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.prediction_horizon = prediction_horizon
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(
            input_dim,
            hidden_dim,
            num_encoder_layers,
            dropout,
            use_attention
        )
        
        # LSTM for sequence modeling
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim * prediction_horizon)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input neural signals (batch, seq_len, input_dim)
        Returns:
            Predicted behavior (batch, prediction_horizon, output_dim)
        """
        # Temporal encoding
        encoded = self.temporal_encoder(x)
        
        # LSTM processing
        lstm_out, _ = self.lstm(encoded)
        last_hidden = lstm_out[:, -1, :]
        
        # Project to prediction horizon
        output = self.output_proj(last_hidden)
        output = output.view(-1, self.prediction_horizon, self.output_dim)
        
        return output


def create_model(model_type: str, config: Dict) -> nn.Module:
    """
    Factory function to create forecasting models.
    
    Args:
        model_type: 'lstm', 'gru', or 'hybrid'
        config: Model configuration dictionary
    """
    if model_type.lower() == 'lstm':
        return LSTMForecaster(**config)
    elif model_type.lower() == 'gru':
        return GRUForecaster(**config)
    elif model_type.lower() == 'hybrid':
        return HybridForecaster(**config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

