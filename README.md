# MediScan-AI

AI-powered medical image analysis system for segmentation and diagnosis.

## Quick Start
```bash
pip install -r requirements.txt
python dashboard.py

## Dataset Information

Due to GitHub storage limitations and medical data privacy concerns,
the full dataset is not included in this repository.

### Dataset Used
This project is designed to work with chest X-ray lung segmentation datasets.

Recommended public dataset:
Chest X-Ray Lung Segmentation Dataset (Kaggle)

Link:
https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation

### How to Use
1. Download the dataset from Kaggle
2. Extract it into the `dataset/` folder
3. Maintain the following structure:

dataset/
├── train/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
