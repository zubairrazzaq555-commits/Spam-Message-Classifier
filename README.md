# 📧 SMS/Email Spam Classifier (Naive Bayes)

## 📌 Project Overview
This project uses **Multinomial Naive Bayes** to classify messages as **Spam** or **Ham (Safe)**. It processes raw text data, cleans it, and uses probability-based learning to detect fraud messages with high accuracy.

## 📊 Performance Metrics
- **Accuracy:** 98.03%
- **Algorithm:** Multinomial Naive Bayes
- **Feature Extraction:** CountVectorizer (Bag of Words)

## 📁 Project Structure
- `data/`: Contains the `spam.csv` dataset.
- `src/`: Python script for model training and prediction.
- `notebooks/`: Jupyter Notebook for step-by-step EDA and testing.
- `reports/`: Contains the Confusion Matrix visualization.

## 🚀 How to Use
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt