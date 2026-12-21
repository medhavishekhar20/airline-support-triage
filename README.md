Airline Customer Support & Feedback Triage Assistant

Live dashboard: https://medhavishekhar20.github.io/airline-support-triage/

An NLP pipeline that reads airline customer tweets and, for each one, predicts the sentiment, the issue category, the urgency and a routing queue. It also shows the most common problems in 8 charts and an interactive triage table.

What it does
Classifies sentiment: negative, neutral or positive
Classifies the issue for negative tweets (Customer Service, Late Flight, Cancelled Flight, Lost Luggage and more)
Sets urgency (High, Medium, Low) and an SLA target
Sends low-confidence predictions to Human Review and the rest to Auto-Route
Writes a short draft action for the support team
Shows everything in one dashboard with filters, search and CSV download
Dataset

Twitter US Airline Sentiment from Kaggle (CrowdFlower, CC BY-NC-SA 4.0). It has 14,640 tweets about six US airlines from February 2015. The raw file is not uploaded here.

Results (held-out test set)
Model	Accuracy	F1
Sentiment, Logistic Regression	78.35%	Macro 0.74
Sentiment, Linear SVC	78.86%	Macro 0.73
Sentiment, Multinomial Naive Bayes	76.95%	Macro 0.66
Issue category, negative tweets	58.22%	Weighted 0.60
Majority-class baseline accuracy: 62.67%
Tweets routed to Human Review: 34.6%
High-urgency tweets: 30.9%
Key findings
United has the most negative tweets (2,394), followed by US Airways (2,100) and American (1,786)
Customer Service Issue is the top complaint (1,842), then Late Flight (1,424)
Words like "delayed", "hours", "cancelled" and "worst" drive negative predictions most
Charts
	
Sentiment	Top issues
Urgency	By airline
Heatmap	Confusion matrix
TF-IDF	Queue
Files
triage_app.py: full pipeline
report.html / index.html: interactive dashboard
triage_predictions.csv: predictions
artifacts/: saved models and metrics (metrics_report.txt, run_summary.json)
requirements.txt: Python packages
How to run
pip install -r requirements.txt
python triage_app.py

Place Tweets.csv from Kaggle in the same folder first.

Limitations
Airline data only, from 2015
Rare issue types are often missed
Urgency uses simple rules and can miss safety issues
The draft actions are templates and need human review
