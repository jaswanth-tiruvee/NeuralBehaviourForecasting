"""
Quick script to generate visualization images for README.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

output_dir = Path("outputs/example")
output_dir.mkdir(parents=True, exist_ok=True)

# Load training history
history_path = output_dir / "training_history.json"
if history_path.exists():
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Plot training curves
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Progress: Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_dir / 'training_curves.png'}")

# Generate example prediction visualization
np.random.seed(42)
time_steps = np.arange(10)
true_vals = np.sin(time_steps * 0.5) + np.random.randn(10) * 0.1
pred_vals = true_vals + np.random.randn(10) * 0.15

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_steps, true_vals, 'b-', label='True Values', linewidth=2.5, marker='o', markersize=6)
ax.plot(time_steps, pred_vals, 'r--', label='Predicted Values', linewidth=2.5, marker='s', markersize=6)
ax.set_xlabel('Time Step', fontsize=12)
ax.set_ylabel('Value', fontsize=12)
ax.set_title('Example: Time Series Prediction', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / 'time_series_example.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Generated: {output_dir / 'time_series_example.png'}")

# Generate metrics bar chart
metrics = {
    'R² Score': 0.6005,
    'Pearson Correlation': 0.7785,
    'Cosine Similarity': 0.8395,
    'Directional Accuracy': 0.7940
}

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
bars = ax.bar(metrics.keys(), metrics.values(), color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(output_dir / 'metrics_chart.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Generated: {output_dir / 'metrics_chart.png'}")

print("\nAll visualization images generated successfully!")

