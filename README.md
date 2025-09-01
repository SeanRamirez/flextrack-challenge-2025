# FlexTrack Challenge 2025

## Overview

This repository contains my solution for the [FlexTrack Challenge 2025](https://www.aicrowd.com/challenges/flextrack-challenge-2025), a machine learning competition focused on detecting demand response events in building energy consumption data.

## Challenge Description

The FlexTrack Challenge aims to build machine learning models that can:
1. **Identify when** demand response events were activated and for **how long**
2. **Measure how much** energy was increased or decreased compared to normal consumption

### Task 1: Classification (Warm-Up Phase) - Current Focus
- **Goal**: Predict demand response flags (-1, 0, +1) from building time-series data
- **Input**: Time-series data with features like temperature, radiation, building power
- **Output**: CSV with (Site, Timestamp, Predicted Flag)
- **Metric**: Geometric Mean Score = √(TPR × TNR)
- **Secondary Metric**: F1-score

### Task 2: Regression (Competition Phase) - Future
- **Goal**: Predict demand response capacity (kW)
- **Output**: CSV with (Site, Timestamp, Demand Response Flag, Demand Response Capacity)

## Dataset

The dataset includes synthetic power consumption data from commercial office buildings at the University of Wollongong, representing different climate zones:

- **Time Resolution**: 15 minutes
- **Features**: 
  - Dry bulb temperature (°C)
  - Global horizontal radiation (W/m²)
  - Building power (kW)
  - Demand response flag (unitless)
  - Demand response capacity (kW) - Competition Phase only

**Sites Available**:
- Sites A, B, C: Available in both phases
- Site D: Available in both phases (DR flag only in Competition Phase)
- Sites E, F: Available only in Competition Phase

## Project Structure

```
flextrack-challenge-2025/
├── data/                   # Data files
│   ├── raw/               # Original, immutable data
│   ├── processed/         # Clean, processed data
│   └── interim/           # Intermediate data transformations
├── src/                   # Source code
│   ├── data/             # Data processing scripts
│   ├── features/         # Feature engineering
│   ├── models/           # Model training and prediction
│   └── visualization/    # Plotting and visualization
├── notebooks/            # Jupyter notebooks for exploration
├── config/               # Configuration files
├── models/               # Trained models
├── results/              # Model results and metrics
├── submissions/          # Competition submissions
├── reports/              # Generated reports
│   ├── figures/          # Generated graphics
│   └── paper/            # Final reports
├── logs/                 # Log files
├── tests/                # Unit tests
└── scripts/              # Utility scripts
```

## Getting Started

### Prerequisites
- Python 3.8+
- Required packages (see `requirements.txt`)

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd flextrack-challenge-2025

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Usage

1. **Data Preparation**:
   ```bash
   python src/data/make_dataset.py
   ```

2. **Feature Engineering**:
   ```bash
   python src/features/build_features.py
   ```

3. **Model Training**:
   ```bash
   python src/models/train_model.py
   ```

4. **Generate Predictions**:
   ```bash
   python src/models/predict_model.py
   ```

## Model Approach

### Current Strategy for Task 1 (Classification)
- **Problem**: Multi-class classification with imbalanced classes (-1, 0, +1)
- **Approach**: Time-series classification using sliding windows
- **Features**: 
  - Lagged power consumption values
  - Rolling statistics (mean, std, min, max)
  - Weather features (temperature, radiation)
  - Time-based features (hour, day of week, season)
- **Models**: 
  - Random Forest
  - XGBoost
  - LSTM/GRU networks
  - Ensemble methods

### Evaluation Strategy
- **Cross-validation**: Time-series split to avoid data leakage
- **Metrics**: Geometric Mean Score (primary), F1-score (secondary)
- **Handling Imbalance**: SMOTE, class weights, focal loss

## Results

### Task 1 Performance
- **Geometric Mean Score**: [To be updated]
- **F1-Score**: [To be updated]
- **Leaderboard Rank**: [To be updated]

## Contributing

This is a competition submission. For questions or issues, please refer to the [official challenge page](https://www.aicrowd.com/challenges/flextrack-challenge-2025).

## License

This project is for the FlexTrack Challenge 2025. Please refer to the challenge rules for usage terms.

## Acknowledgments

- University of Wollongong for organizing the challenge
- NSW Digital Infrastructure for Energy Flexibility project
- RACE for 2030 Cooperative Research Centre
