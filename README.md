# Email Spam Detector

Binary text classifier using Logistic Regression and CountVectorizer achieving 100% accuracy on synthetic email dataset.

## Overview

Machine learning model that classifies emails as spam or legitimate (ham). Uses bag-of-words text representation and logistic regression for binary classification.

## Performance

- **Accuracy**: 100%
- **Precision**: 100% (both spam and ham)
- **Recall**: 100% (both spam and ham)
- **F1-Score**: 100%

![Confusion Matrix](spam_confusion_matrix.png)

## Dataset

Synthetic email dataset created for demonstration:
- Total emails: 1,200
- Spam: 600 (50%)
- Ham: 600 (50%)
- Train/test split: 80/20

### Sample Messages

**Spam keywords**: congratulations, urgent, offer, money, cash, free, prize, win, buy, click

**Ham keywords**: meeting, schedule, project, report, update, work, team, hello, thanks, please

## Technical Implementation

### Text Vectorization
- **Method**: CountVectorizer (Bag of Words)
- **Features**: Top 20 words
- **Vocabulary**: ['buy', 'cash', 'click', 'congratulations', 'free', 'hello', 'meeting', 'money', 'offer', 'please', 'prize', 'project', 'report', 'schedule', 'team', 'thanks', 'update', 'urgent', 'win', 'work']

### Model
- **Algorithm**: Logistic Regression
- **Max iterations**: 1000
- **Feature matrix**: (1200, 20)

## Technologies

- Python 
- scikit-learn
- pandas
- NumPy
- matplotlib
- seaborn

## Installation

```bash
git clone https://github.com/varadshajith/email-spam-detector.git
cd email-spam-detector
pip install -r requirements.txt
```

## Usage

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Vectorize text
vectorizer = CountVectorizer(max_features=20)
X = vectorizer.fit_transform(messages)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
prediction = model.predict(new_email)
# 0 = Ham (legitimate), 1 = Spam
```

## Project Structure

```
email-spam-detector/
├── spam_detector.ipynb
├── spam_confusion_matrix.png
├── README.md
└── requirements.txt
```

## How It Works

1. **Text Preprocessing**: Convert emails to lowercase, count word frequencies
2. **Vectorization**: Transform text into numerical features using word counts
3. **Training**: Logistic regression learns patterns distinguishing spam from ham
4. **Prediction**: New emails classified based on learned word patterns

## Results Analysis

Perfect accuracy achieved due to:
- Clear separation between spam and ham vocabulary
- Synthetic dataset with distinct patterns
- Appropriate feature selection (top 20 words)
- Sufficient training data (960 samples)

Note: Real-world spam detection requires larger datasets, more sophisticated preprocessing, and handles adversarial examples.

## License

MIT License

## Contact

Varad Shajith
- GitHub: [@varadshajith](https://github.com/varadshajith)
- Email: varadshajith@gmail.com
