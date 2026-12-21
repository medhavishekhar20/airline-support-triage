# ✈️ Airline Customer Support & Feedback Triage Assistant

An NLP-based project that analyzes airline customer tweets and automatically identifies customer sentiment, complaint categories, urgency levels, and support routing.

## 🌐 Live Dashboard

**[Click here to view the Live Dashboard](https://medhavishekhar20.github.io/airline-support-triage/)**

## 📌 Project Overview

The Airline Customer Support & Feedback Triage Assistant uses Natural Language Processing (NLP) and Machine Learning to analyze customer feedback from airline-related tweets.

The system helps identify customer complaints, understand their sentiment, prioritize urgent issues, and support customer service teams in handling feedback efficiently.

It also provides an interactive dashboard with visualizations and an interactive triage table.

## 🚀 Key Features

- **Sentiment Analysis:** Classifies customer feedback into Positive, Negative, and Neutral.
- **Issue Classification:** Identifies complaint categories such as Customer Service, Late Flight, Cancelled Flight, Lost Luggage, and other issues.
- **Urgency Detection:** Assigns High, Medium, or Low urgency levels.
- **Support Routing:** Sends low-confidence predictions for Human Review and routes the remaining predictions automatically.
- **AI-Assisted Responses:** Generates short draft actions for the customer support team.
- **Interactive Dashboard:** Displays results through charts, filters, search, and an interactive triage table.
- **CSV Download:** Allows users to download prediction results.

## 📊 Dataset

**Dataset:** Twitter US Airline Sentiment

**Source:** Kaggle (CrowdFlower)

**License:** CC BY-NC-SA 4.0

The dataset contains 14,640 tweets related to six US airlines, collected in February 2015.

The original raw dataset is not included in this repository.

## 🤖 Machine Learning Models

The project uses the following machine learning models for sentiment classification:

| Model | Accuracy | Macro F1 Score |
|---|---:|---:|
| Logistic Regression | 78.35% | 0.74 |
| Linear SVC | 78.86% | 0.73 |
| Multinomial Naive Bayes | 76.95% | 0.66 |

**Majority-Class Baseline Accuracy:** 62.67%

The models are evaluated using a held-out test set.

## 📈 Key Results and Findings

- Negative tweets account for 58.22% of the dataset.
- Customer Service is the most common complaint category, with 1,842 complaints.
- Late Flight is another major complaint category, with 1,424 complaints.
- United Airlines has the highest number of negative tweets (2,394), followed by US Airways (2,100) and American Airlines (1,786).
- Approximately 34.6% of tweets are routed for Human Review.
- Approximately 30.9% of tweets are classified as High Urgency.

Words such as "delayed", "hours", "cancelled", and "worst" are among the important terms associated with negative sentiment predictions.

## 📉 Dashboard Visualizations

The project includes eight visualizations:

1. Sentiment Distribution
2. Top Negative Issues
3. Urgency Breakdown
4. Complaints by Airline
5. Airline Issue Heatmap
6. Sentiment Confusion Matrix
7. Top TF-IDF Drivers
8. Queue Urgency Stacked Chart

These visualizations help understand customer sentiment, complaint patterns, airline performance, and urgency distribution.

## 📁 Project Structure

```text
airline-support-triage/
│
├── artifacts/
│
├── 1_sentiment_distribution.png
├── 2_top_negative_issues.png
├── 3_urgency_breakdown.png
├── 4_complaints_by_airline.png
├── 5_airline_issue_heatmap.png
├── 6_sentiment_confusion_matrix.png
├── 7_top_tfidf_drivers.png
├── 8_queue_urgency_stacked.png
│
├── README.md
├── index.html
├── report.html
├── requirements.txt
├── triage_app.py
└── triage_predictions.csv
```

## ⚙️ Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/medhavishekhar20/airline-support-triage.git
```

### Step 2: Open the Project Folder

```bash
cd airline-support-triage
```

### Step 3: Install Required Packages

```bash
pip install -r requirements.txt
```

### Step 4: Add the Dataset

Download the Twitter US Airline Sentiment dataset from Kaggle and place `Tweets.csv` in the project folder.

### Step 5: Run the Application

```bash
python triage_app.py
```

## ⚠️ Limitations

- The system is trained on airline-related tweets from 2015.
- It may not perform equally well on feedback from other industries.
- Rare complaint categories may not always be identified correctly.
- Urgency detection uses simple rules and may miss some important situations.
- Generated draft actions are templates and require human review before use.

## 🔮 Future Improvements

- Train the models using more recent customer feedback.
- Improve issue classification for rare complaint categories.
- Develop more advanced urgency detection.
- Improve the accuracy of automated response suggestions.
- Extend the system to support additional industries and languages.

## 👩‍💻 Author

**Medhavi**

GitHub: [@medhavishekhar20](https://github.com/medhavishekhar20)

---

*This project demonstrates the use of Natural Language Processing, Machine Learning, sentiment analysis, text classification, and interactive data visualization for airline customer support and feedback management.*
