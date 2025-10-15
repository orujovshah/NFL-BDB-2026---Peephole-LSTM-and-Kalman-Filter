# NFL Big Data Bowl 2026 - Player Trajectory Prediction

Deep learning solution for predicting NFL player trajectories using Peephole LSTM with physics-informed constraints and Kalman filtering.

## Overview

This project predicts future positions of NFL players using tracking data from the 2023 season. The model combines:

- **Peephole LSTM**: Enhanced recurrent architecture for temporal sequence modeling
- **Physics-Informed Constraints**: Realistic acceleration and velocity bounds
- **Kalman Filtering**: Post-processing smoothing for trajectory refinement
- **5-Fold Cross-Validation**: Robust model evaluation and ensemble predictions

## Quick Start

### 1. Setup Environment
See [SETUP.md](SETUP.md) for detailed installation instructions.

```bash
# Create environment and install dependencies
python -m venv nfl_env
source nfl_env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Download Data
Download competition data from [Kaggle](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/data) to:
```
/kaggle/input/nfl-big-data-bowl-2026-prediction/
```

### 3. Run Training
```bash
jupyter notebook nfl-trajectory-peephole-lstm-physics-kalman.ipynb
```

Run all cells to train the model and generate predictions (~3-5 hours on GPU).

## Features

### Model Architecture
- **Input**: 10 timesteps of player position, velocity, acceleration
- **Hidden Units**: 256-dimensional LSTM with peephole connections
- **Output**: 30 future position predictions (x, y coordinates)
- **Regularization**: Dropout (0.3), gradient clipping, early stopping

### Data Engineering
- Physics-derived features (speed, direction, momentum)
- Temporal differences and acceleration metrics
- Player role encoding (ball carrier, blockers, tacklers)
- Standardized feature scaling

### Training Strategy
- 5-fold stratified cross-validation
- AdamW optimizer with weight decay
- ReduceLROnPlateau learning rate scheduling
- Early stopping with 30-epoch patience

## Results

After training, the following files are generated:

```
outputs/
└── model_checkpoints_YYYYMMDD_HHMMSS/
    ├── model_fold1.pth through model_fold5.pth
    ├── scaler_fold*.pkl
    ├── config.json
    └── training_results.json

submission.csv                    # Kaggle submission file
loss_curves.png                   # Training/validation curves
smoothing_comparison.png          # Kalman filter effects
field_trajectories.png            # Sample predictions
improvement_stats.png             # Performance metrics
```

### Performance Metrics
- **RMSE**: ~1.2-1.5 yards (varies by fold)
- **Kalman Smoothing**: Reduces jitter by 15-20%
- **Inference Speed**: ~1000 predictions/second (GPU)

## Project Structure

```
nfl-big-data-bowl-2026/
├── nfl-trajectory-peephole-lstm-physics-kalman.ipynb   # Main training notebook
├── understand-the-data.ipynb                           # Data exploration
├── requirements.txt                                    # Python dependencies
├── SETUP.md                                           # Detailed setup guide
├── outputs/                                           # Model checkpoints
└── kaggle/input/                                      # Competition data
```

## Key Configuration

Adjust training parameters in the notebook:

```python
class Config:
    EPOCHS = 200              # Training epochs
    BATCH_SIZE = 256          # Batch size (reduce if OOM)
    N_FOLDS = 5               # Cross-validation folds
    LEARNING_RATE = 0.001     # Initial learning rate
    HIDDEN_SIZE = 256         # LSTM hidden units
    DROPOUT = 0.3             # Dropout rate
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.8+ | 3.10 |
| RAM | 8GB | 16GB+ |
| GPU VRAM | - | 8GB+ |
| Disk Space | 10GB | 20GB |
| Training Time | 8h (CPU) | 3-4h (GPU) |

## Troubleshooting

**Out of Memory?** Reduce `BATCH_SIZE` to 128 or 64

**Training Too Slow?** Use free GPU on [Google Colab](https://colab.research.google.com/) or [Kaggle Notebooks](https://www.kaggle.com/code)

**Missing Dependencies?** Run `pip install --upgrade -r requirements.txt`

For detailed troubleshooting, see [SETUP.md](SETUP.md#troubleshooting).

## Competition

- **Event**: [NFL Big Data Bowl 2026](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction)
- **Task**: Predict player trajectories 3 seconds into the future
- **Metric**: Root Mean Squared Error (RMSE)
- **Data**: NFL Next Gen Stats tracking data from 2023 season

## License

MIT License - Free to use and modify

## Acknowledgments

Built for the NFL Big Data Bowl 2026 competition. Thanks to the NFL and Kaggle for providing the data and platform.