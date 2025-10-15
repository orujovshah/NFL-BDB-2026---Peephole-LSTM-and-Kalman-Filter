# Setup Instructions for NFL Player Tracking Model

## System Requirements

### Minimum:
- Python 3.8+
- 8GB RAM
- 10GB free disk space
- CPU (training will be slow ~8 hours)

### Recommended:
- Python 3.10
- 16GB+ RAM
- 20GB free disk space
- NVIDIA GPU with 8GB+ VRAM (training ~3-4 hours)
- CUDA 11.8 or 12.1

---

## Installation Steps

### 1. Create Virtual Environment
```bash
# Using venv (built-in)
python -m venv nfl_env
source nfl_env/bin/activate  # On Windows: nfl_env\Scripts\activate

# OR using conda
conda create -n nfl_env python=3.10
conda activate nfl_env
```

### 2. Install PyTorch

**For GPU (CUDA 11.8):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**For GPU (CUDA 12.1):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**For CPU only:**
```bash
pip install torch torchvision
```

### 3. Install Other Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x
CUDA Available: True  # (or False if CPU-only)
```

---

## Data Setup

### Download Competition Data

1. Go to: https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/data
2. Download and extract to: `/kaggle/input/nfl-big-data-bowl-2026-prediction/`

**Expected structure:**
```
/kaggle/input/nfl-big-data-bowl-2026-prediction/
├── train/
│   ├── input_2023_w01.csv
│   ├── output_2023_w01.csv
│   ├── ... (weeks 02-18)
├── test_input.csv
└── test.csv
```

**OR** update the path in notebook:
```python
class Config:
    DATA_DIR = Path("./data/nfl-big-data-bowl-2026-prediction/")  # Change this
```

---

## Running the Notebook

### Option 1: Jupyter Notebook
```bash
jupyter notebook
# Open: NFL-Tracking-PeepholeLSTM-Physics-Kalman-v1.ipynb
# Run all cells
```

### Option 2: JupyterLab
```bash
jupyter lab
# Open the notebook and run
```

### Option 3: VS Code
```bash
code .
# Open .ipynb file
# Select Python interpreter from nfl_env
# Run cells
```

---

## Training Configuration

**Quick Test (30 mins):**
```python
class Config:
    N_FOLDS = 2
    EPOCHS = 50
    PATIENCE = 10
    BATCH_SIZE = 512
```

**Full Training (3-5 hours GPU):**
```python
class Config:
    N_FOLDS = 5
    EPOCHS = 200
    PATIENCE = 30
    BATCH_SIZE = 256
```

---

## Memory Requirements

| Component | CPU RAM | GPU VRAM |
|-----------|---------|----------|
| Data Loading | 4GB | - |
| Feature Engineering | 6GB | - |
| Model Training | 4GB | 6GB |
| **Total** | **~14GB** | **~6GB** |

**If running out of memory:**
- Reduce `BATCH_SIZE` to 128 or 64
- Reduce `N_FOLDS` to 3
- Process data in chunks

---

## Troubleshooting

### Issue: CUDA out of memory
**Solution:**
```python
Config.BATCH_SIZE = 128  # or 64
```

### Issue: CPU too slow
**Solution:**
- Use Google Colab (free GPU)
- Use Kaggle Notebooks (free GPU)
- Rent cloud GPU (AWS, GCP, vast.ai)

### Issue: ModuleNotFoundError
**Solution:**
```bash
pip install --upgrade -r requirements.txt
```

### Issue: Data not found
**Solution:**
- Check `Config.DATA_DIR` path
- Verify files exist
- Check file permissions

---

## Performance Benchmarks

| Hardware | Training Time (5 folds) |
|----------|-------------------------|
| RTX 4090 | ~2.5 hours |
| RTX 3090 | ~3.5 hours |
| RTX 3070 | ~5 hours |
| CPU (AMD Ryzen 9) | ~8 hours |
| CPU (Intel i7) | ~10 hours |

---

## Output Files

After training, you'll have:
```
outputs/
└── model_checkpoints_YYYYMMDD_HHMMSS/
    ├── model_fold1.pth (50MB each)
    ├── model_fold2.pth
    ├── ... (folds 3-5)
    ├── scaler_fold*.pkl
    ├── config.json
    ├── training_results.json
    └── README.md

submission.csv (competition submission)

# Visualizations
loss_curves.png
smoothing_comparison.png
field_trajectories.png
improvement_stats.png
```

---

## Contact & Support

- Kaggle Discussion: [Competition Forum]
- Issues: Create GitHub issue
- Questions: Check notebook comments

---

## License

MIT License - Feel free to use and modify!
