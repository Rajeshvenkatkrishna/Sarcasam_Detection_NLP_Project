Sarcasm Detection using Machine Learning

This project implements a sarcasm detection system using classical Machine Learning techniques on news headlines.
 Dataset
Source: News Headlines Dataset for Sarcasm Detection
Size: 28,619 headlines
Labels:
 `1` → Sarcastic
 `0` → Not Sarcastic

The dataset is automatically downloaded when the script is executed.
 -->Techniques Used
 Text preprocessing (lowercasing, URL removal)
 TF-IDF vectorization
 Logistic Regression classifier
 Train-test split
 Model evaluation using accuracy and classification metrics

## Model Performance
- Accuracy: ~80-85%
- Proper evaluation with no data leakage

## Installation

```bash
pip install -r requirements.txt
