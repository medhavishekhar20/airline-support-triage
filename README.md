# Airline Support & Feedback Triage Assistant

An NLP and GenAI-assisted customer support triage pipeline built on airline customer tweets (`Tweets.csv`). It cleans raw messages, classifies sentiment and negative issue categories, assigns urgency levels, visualizes top complaints, and generates an AI summary checklist for the top 5 negative issues.

## Key Features
- **Text Cleaning & Classification:** Logistic Regression models trained on TF-IDF features
  - **Sentiment model:** `0.8001` accuracy, `0.7883` weighted F1
  - **Negative reason model:** `0.6414` accuracy, `0.6041` weighted F1 *(excluding "Can't Tell")*
- **Urgency Triage (`triage()`):**
  - **High:** `Cancelled Flight`, `Lost Luggage`, or urgent/stranded keywords
  - **Medium:** Other negative complaints
  - **Low:** Non-complaints / positive messages
- **AI Summaries & Quality Check:** Summarizes the top 5 negative issues with Relevance, Grounding, and Clarity scores.

## Repository Files
- `Airline_Support_Triage (1).ipynb` — Complete runnable notebook with saved outputs, metrics, inline chart, and populated checklist table
- `triage_predictions (1).csv` — Sample triage predictions (`Message`, `Sentiment`, `Issue`, `Urgency`)
- `summary_checklist (1).csv` — Top 5 negative issues with AI summaries and quality evaluation scores
- `top_negative_issues (1).png` — Horizontal bar chart of the most common negative complaint reasons

## Visualization
![Top Negative Issues](top_negative_issues%20(1).png)
