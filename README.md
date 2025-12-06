# Neural Behavior Forecasting Pipeline

A comprehensive deep learning framework for forecasting behavioral patterns from neural signals using PyTorch. This pipeline enables rapid experimentation and reproducible research for neuroscience workflows analyzing behavior and decisions.

## Features

- **Deep Recurrent Models**: LSTM, GRU, and hybrid architectures with temporal encoding modules for long-horizon sequence modeling
- **Advanced Preprocessing**: Signal denoising layers and multimodal dataset alignment for cleaning noisy signals and synchronizing different data modalities
- **Comprehensive Evaluation**: Benchmarking suite with multiple metrics (MSE, RMSE, MAE, R², Pearson correlation, directional accuracy) ensuring reliability for neuroscience workflows
- **Reproducible Training**: Configurable training pipeline with early stopping, learning rate scheduling, and checkpoint management enabling rapid experimentation for lab teams

## Quick Start (2 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Example
```bash
python example_usage.py
```

That's it! The script will train a model and show evaluation results.

**For full training pipeline:**
```bash
python main.py --config config.yaml --mode both
```

## Results

### Training Performance

The pipeline was tested with an LSTM model on synthetic neural-behavior data. Here are the results:

| Metric | Value |
|--------|-------|
| **Final Train Loss** | 0.0144 |
| **Final Validation Loss** | 0.0143 |
| **R² Score** | 0.6005 (60% variance explained) |
| **Pearson Correlation** | 0.7785 |
| **Cosine Similarity** | 0.8395 |
| **Directional Accuracy** | 0.7940 (79.4%) |
| **RMSE** | 0.1202 |
| **MAE** | 0.0951 |

**Training Details:**
- Model: LSTM with 15,886 parameters
- Epochs: 22 (early stopping triggered)
- Training time: ~2 seconds on CPU

![Training Curves](outputs/example/training_curves.png)

### Evaluation Metrics

![Performance Metrics](outputs/example/metrics_chart.png)

### Example Predictions

![Time Series Prediction](outputs/example/time_series_example.png)

## Project Structure

```
NeuralBehaviorForecastingPipeline/
├── models/
│   └── forecasting_models.py    # LSTM, GRU, and hybrid forecasting models
├── utils/
│   ├── preprocessing.py          # Signal cleaning and multimodal alignment
│   ├── training.py               # Reproducible training pipeline
│   └── evaluation.py             # Evaluation metrics and visualization
├── notebooks/                    # Jupyter notebooks for exploration
├── outputs/                      # Training outputs and results
├── data/                         # Data directory
├── config.yaml                   # Configuration file
├── main.py                       # Main training/evaluation script
└── requirements.txt              # Python dependencies
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd NeuralBehaviorForecastingPipeline
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training a Model

Train and evaluate in one command:
```bash
python main.py --config config.yaml --mode both
```

Or just train:
```bash
python main.py --config config.yaml --mode train
```

### Configuration

Edit `config.yaml` to customize:
- Model architecture (LSTM, GRU, or hybrid)
- Training hyperparameters
- Data preprocessing options
- Evaluation settings

Example configuration:
```yaml
model:
  type: "hybrid"
  parameters:
    input_dim: 32
    hidden_dim: 64
    output_dim: 4
    prediction_horizon: 10

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  optimizer: "adam"
```

### Evaluation

Evaluate a trained model:
```bash
python main.py --config config.yaml --mode eval
```

The evaluation suite generates:
- Comprehensive metrics report
- Prediction vs. true value scatter plots
- Time series prediction visualizations

## Model Architectures

### LSTM Forecaster
Standard LSTM-based architecture for temporal sequence modeling.

### GRU Forecaster
Gated Recurrent Unit variant, often faster than LSTM with similar performance.

### Hybrid Forecaster
Combines temporal encoding modules with attention mechanisms and LSTM layers for enhanced long-horizon forecasting.

## Preprocessing

The pipeline includes sophisticated preprocessing capabilities:

- **Signal Denoising**: Neural network-based denoising with learnable filters
- **Classical Filtering**: Notch filters (60 Hz removal), bandpass filtering
- **Normalization**: Robust scaling and standardization
- **Multimodal Alignment**: Synchronize datasets with different sampling rates and timestamps

## Evaluation Metrics

The evaluation suite provides comprehensive metrics:

- **MSE/RMSE**: Mean squared error and root mean squared error
- **MAE**: Mean absolute error
- **R²**: Coefficient of determination
- **Pearson Correlation**: Linear correlation coefficient
- **Cosine Similarity**: Directional similarity measure
- **Explained Variance**: Variance explained by predictions
- **Directional Accuracy**: Percentage of correct direction predictions (useful for behavioral forecasting)

## Reproducibility

The pipeline ensures reproducibility through:

- Configurable random seeds
- Configuration file saving
- Model checkpointing
- Training history logging
- Complete experiment tracking

## Use Cases

- **Neuroscience Research**: Forecast behavioral outcomes from neural recordings
- **Decision Analysis**: Predict decision patterns from neural signals
- **Clinical Applications**: Early detection and forecasting of behavioral changes
- **Lab Workflows**: Rapid experimentation with different model architectures

## Requirements

- Python 3.7+
- PyTorch 1.8+
- NumPy, Pandas
- scikit-learn
- Matplotlib, Seaborn
- scipy (for signal processing)

See `requirements.txt` for complete list.

## Citation

If you use this pipeline in your research, please cite:

```
Neural Behavior Forecasting Pipeline – Python, PyTorch, Time-Series DL 2024
• Built forecasting models mapping behavioral patterns to neural signals using deep recurrent, temporal encoding modules.
• Designed preprocessing layers cleaning noisy signals and aligning multimodal datasets for long-horizon sequence modeling.
• Implemented evaluation suites benchmarking predictions across metrics ensuring reliability for neuroscience workflows.
• Delivered reproducible training pipelines enabling rapid experimentation for lab teams analyzing behavior and decisions.
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
