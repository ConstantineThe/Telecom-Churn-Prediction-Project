data-ai-week-3/

# Telecom Churn Prediction

## Overview
This project provides a simple, automated pipeline for predicting customer churn using a telecom dataset and a machine learning model.

## Project Structure
```
data-ai-week-3/
├── data/
│   └── telecom_churn_dataset.csv   # Main dataset
├── run_churn_prediction.py         # Main script for churn prediction
├── requirements.txt                # Project dependencies
├── LICENSE
└── README.md
```

## Installation

1. Create a virtual environment:
  ```bash
  python -m venv venv
  source venv/bin/activate  # On Windows: venv\Scripts\activate
  ```
2. Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Usage

Run the churn prediction pipeline:
```bash
python run_churn_prediction.py
```

You can also specify options:
```bash
python run_churn_prediction.py --model tree
```

## Data

The main dataset is `data/telecom_churn_dataset.csv`, which contains customer features and a churn label. You can replace this file with your own data as long as the columns match.

## License

This project is licensed under the GNU GPL v3 License - see the LICENSE file for details.
