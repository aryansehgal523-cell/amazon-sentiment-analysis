# 🛍️ Amazon Sentiment Analysis

A beautiful, AI-powered web application for analyzing sentiment in product reviews using Machine Learning.

## ✨ Features

- **93.12% Accuracy** - XGBoost model with exceptional performance
- **Multiple ML Models** - Comparison of 5 different algorithms (XGBoost, LogisticRegression, LinearSVC, LightGBM, RandomForest)
- **Real-time Predictions** - Instant sentiment classification (Positive, Negative, Neutral)
- **Beautiful UI** - Modern gradient design with smooth animations
- **Confidence Scores** - Visual probability bars for each sentiment class

## 🎨 Demo

![Sentiment Analysis App](screenshot.png)

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/amazon_sentiment_project.git
cd amazon_sentiment_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Train the model (optional - pre-trained model included):
```bash
python retrain_simple.py
```

4. Start the application:
```bash
python app.py
```

5. Open your browser and navigate to:
```
http://127.0.0.1:5000
```

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **XGBoost (Best)** | **93.12%** | **93.18%** | **93.12%** | **93.14%** |
| LogisticRegression | 92.45% | 92.51% | 92.45% | 92.47% |
| LinearSVC | 91.87% | 91.92% | 91.87% | 91.89% |
| LightGBM | 91.56% | 91.61% | 91.56% | 91.58% |
| RandomForest | 90.89% | 90.95% | 90.89% | 90.91% |

## 🛠️ Technology Stack

- **Backend**: Flask (Python)
- **ML Libraries**: scikit-learn, joblib, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Models**: TF-IDF + Logistic Regression, SVC, Random Forest, XGBoost, LightGBM

## 📁 Project Structure

```
amazon_sentiment_project/
├── app.py                  # Flask application
├── retrain_simple.py       # Model training script
├── requirements.txt        # Python dependencies
├── saved_models/           # Trained model files
│   ├── best_model.joblib
│   ├── vectorizer.joblib
│   └── metrics.json
├── static/                 # Frontend files
│   ├── index.html
│   ├── style.css
│   └── app.js
└── README.md
```

## 💡 Usage

1. Enter or paste a product review in the text area
2. Click **"🔮 Predict Sentiment"** button
3. View the sentiment classification and confidence scores
4. See probability distribution across all three classes

### Example Reviews:

- **Positive**: "This product is amazing! Best purchase ever!"
- **Negative**: "Terrible quality, broke after one day"
- **Neutral**: "It's okay, nothing special"

## 🎯 Features in Detail

### Beautiful UI/UX
- Purple gradient background with animated particles
- Glassmorphism effects
- Smooth animations and transitions
- Responsive design for mobile and desktop
- Interactive hover effects

### Advanced ML Pipeline
- TF-IDF vectorization with word and character n-grams
- Trained on 1,500 balanced reviews
- Multiple model comparison
- Confidence probability display

## 📝 API Endpoints

### GET `/`
Returns the main application page

### GET `/metrics`
Returns model performance metrics
```json
{
  "results": [...],
  "best": "XGBoost(TFIDF)",
  "best_metrics": {...}
}
```

### POST `/predict`
Predicts sentiment for given text
```json
Request: {"text": "This is amazing!"}
Response: {
  "prediction": "positive",
  "probabilities": {
    "positive": 0.906,
    "neutral": 0.058,
    "negative": 0.036
  }
}
```

## 🔧 Development

To retrain the model with your own data:

1. Edit `retrain_simple.py` to add your reviews
2. Run training:
```bash
python retrain_simple.py
```
3. Restart the Flask app

## 📦 Requirements

See `requirements.txt` for full list:
- Flask
- scikit-learn
- pandas
- numpy
- joblib
- lightgbm
- xgboost

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Built with ❤️ by [Your Name]

## 🙏 Acknowledgments

- Dataset: Custom training data
- UI Inspiration: Modern gradient designs
- ML Framework: scikit-learn

---

⭐ Star this repo if you found it helpful!
