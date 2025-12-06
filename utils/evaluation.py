"""
Evaluation suites for benchmarking predictions across multiple metrics
ensuring reliability for neuroscience workflows.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns


class MetricsCalculator:
    """
    Comprehensive metrics calculator for neuroscience forecasting evaluation.
    """
    
    def __init__(self):
        self.metrics = {}
        
    def calculate_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error."""
        return mean_squared_error(y_true.flatten(), y_pred.flatten())
    
    def calculate_rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return np.sqrt(self.calculate_mse(y_true, y_pred))
    
    def calculate_mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Error."""
        return mean_absolute_error(y_true.flatten(), y_pred.flatten())
    
    def calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """R-squared coefficient of determination."""
        return r2_score(y_true.flatten(), y_pred.flatten())
    
    def calculate_pearson_correlation(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        axis: Optional[int] = None
    ) -> float:
        """Pearson correlation coefficient."""
        if axis is None:
            y_true_flat = y_true.flatten()
            y_pred_flat = y_pred.flatten()
        else:
            y_true_flat = y_true
            y_pred_flat = y_pred
            
        corr_matrix = np.corrcoef(y_true_flat, y_pred_flat)
        return corr_matrix[0, 1] if corr_matrix.shape == (2, 2) else np.nan
    
    def calculate_cosine_similarity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Cosine similarity between true and predicted vectors."""
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        dot_product = np.dot(y_true_flat, y_pred_flat)
        norm_true = np.linalg.norm(y_true_flat)
        norm_pred = np.linalg.norm(y_pred_flat)
        
        if norm_true == 0 or norm_pred == 0:
            return 0.0
            
        return dot_product / (norm_true * norm_pred)
    
    def calculate_explained_variance(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Explained variance score."""
        diff_var = np.var(y_true - y_pred)
        true_var = np.var(y_true)
        
        if true_var == 0:
            return 1.0 if diff_var == 0 else 0.0
            
        return 1 - (diff_var / true_var)
    
    def calculate_directional_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """
        Directional accuracy: percentage of correct direction predictions.
        Useful for behavioral forecasting.
        """
        if y_true.shape[-1] < 2:
            return np.nan
            
        # Compute differences to get direction
        true_diff = np.diff(y_true, axis=-1)
        pred_diff = np.diff(y_pred, axis=-1)
        
        # Check if directions match
        correct = np.sign(true_diff) == np.sign(pred_diff)
        return np.mean(correct)
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate all available metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metric names and values
        """
        metrics = {
            'MSE': self.calculate_mse(y_true, y_pred),
            'RMSE': self.calculate_rmse(y_true, y_pred),
            'MAE': self.calculate_mae(y_true, y_pred),
            'R2': self.calculate_r2(y_true, y_pred),
            'Pearson_Correlation': self.calculate_pearson_correlation(y_true, y_pred),
            'Cosine_Similarity': self.calculate_cosine_similarity(y_true, y_pred),
            'Explained_Variance': self.calculate_explained_variance(y_true, y_pred),
            'Directional_Accuracy': self.calculate_directional_accuracy(y_true, y_pred)
        }
        
        return metrics


class PredictionVisualizer:
    """
    Visualization tools for prediction analysis and neuroscience workflows.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        sns.set_style("whitegrid")
        
    def plot_predictions_vs_true(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        title: str = "Predictions vs True Values"
    ):
        """
        Plot predictions against true values for each feature.
        """
        if y_true.ndim == 3:  # (batch, horizon, features)
            y_true = y_true.reshape(-1, y_true.shape[-1])
            y_pred = y_pred.reshape(-1, y_pred.shape[-1])
        elif y_true.ndim == 2:
            if y_true.shape[0] > y_true.shape[1]:
                y_true = y_true.T
                y_pred = y_pred.T
        
        n_features = y_true.shape[-1] if y_true.ndim == 2 else 1
        
        if n_features == 1:
            n_cols = 1
            n_rows = 1
        else:
            n_cols = min(3, n_features)
            n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=self.figsize)
        axes = np.array(axes).flatten() if n_features > 1 else [axes]
        
        for i in range(n_features):
            ax = axes[i]
            true_vals = y_true[:, i] if y_true.ndim == 2 else y_true.flatten()
            pred_vals = y_pred[:, i] if y_pred.ndim == 2 else y_pred.flatten()
            
            ax.scatter(true_vals, pred_vals, alpha=0.5, s=20)
            
            # Add diagonal line
            min_val = min(true_vals.min(), pred_vals.min())
            max_val = max(true_vals.max(), pred_vals.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            
            # Calculate R2 for this feature
            r2 = r2_score(true_vals, pred_vals)
            ax.set_xlabel('True Values')
            ax.set_ylabel('Predicted Values')
            feature_name = feature_names[i] if feature_names and i < len(feature_names) else f'Feature {i+1}'
            ax.set_title(f'{feature_name} (R² = {r2:.3f})')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_time_series_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sample_idx: int = 0,
        feature_idx: int = 0,
        save_path: Optional[str] = None,
        title: str = "Time Series Predictions"
    ):
        """
        Plot time series predictions for a specific sample and feature.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if y_true.ndim == 3:  # (batch, horizon, features)
            true_vals = y_true[sample_idx, :, feature_idx]
            pred_vals = y_pred[sample_idx, :, feature_idx]
        else:
            true_vals = y_true[:, feature_idx] if y_true.ndim == 2 else y_true
            pred_vals = y_pred[:, feature_idx] if y_pred.ndim == 2 else y_pred
        
        time_steps = np.arange(len(true_vals))
        
        ax.plot(time_steps, true_vals, 'b-', label='True', linewidth=2)
        ax.plot(time_steps, pred_vals, 'r--', label='Predicted', linewidth=2)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_metrics_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None
    ):
        """
        Plot comparison of metrics across different models or conditions.
        """
        metric_names = list(list(metrics_dict.values())[0].keys())
        model_names = list(metrics_dict.keys())
        
        # Select metrics suitable for comparison
        comparison_metrics = ['R2', 'Pearson_Correlation', 'Cosine_Similarity', 
                            'Directional_Accuracy', 'RMSE']
        comparison_metrics = [m for m in comparison_metrics if m in metric_names]
        
        n_metrics = len(comparison_metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(comparison_metrics):
            values = [metrics_dict[model][metric] for model in model_names]
            axes[idx].bar(model_names, values)
            axes[idx].set_title(metric)
            axes[idx].set_ylabel('Score')
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()


class EvaluationSuite:
    """
    Complete evaluation suite for benchmarking predictions.
    """
    
    def __init__(self, metrics_calculator: Optional[MetricsCalculator] = None):
        self.metrics_calc = metrics_calculator or MetricsCalculator()
        self.visualizer = PredictionVisualizer()
        
    def evaluate(
        self,
        model: nn.Module,
        data_loader,
        device: str = 'cpu',
        return_predictions: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            model: Trained PyTorch model
            data_loader: DataLoader for evaluation data
            device: Device to run evaluation on
            return_predictions: Whether to return predictions along with metrics
            
        Returns:
            Dictionary of metrics, optionally with predictions
        """
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for neural_input, behavior_target in data_loader:
                neural_input = neural_input.to(device)
                behavior_target = behavior_target.to(device)
                
                predictions = model(neural_input)
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(behavior_target.cpu().numpy())
        
        y_pred = np.concatenate(all_predictions, axis=0)
        y_true = np.concatenate(all_targets, axis=0)
        
        metrics = self.metrics_calc.calculate_all_metrics(y_true, y_pred)
        
        if return_predictions:
            return metrics, y_true, y_pred
        return metrics
    
    def generate_evaluation_report(
        self,
        metrics: Dict[str, float],
        save_dir: Optional[str] = None
    ) -> str:
        """
        Generate a text report of evaluation metrics.
        """
        report = "=" * 60 + "\n"
        report += "EVALUATION REPORT\n"
        report += "=" * 60 + "\n\n"
        
        for metric_name, value in metrics.items():
            if not np.isnan(value):
                report += f"{metric_name:25s}: {value:10.4f}\n"
        
        report += "\n" + "=" * 60 + "\n"
        
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            report_path = os.path.join(save_dir, "evaluation_report.txt")
            with open(report_path, 'w') as f:
                f.write(report)
        
        return report

