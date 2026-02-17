# AI-Based Fake News Detection System
This project is an AI-powered web application that detects whether a news article is real or fake using Natural Language Processing (NLP) and Machine Learning (Naive Bayes with TF-IDF features).  
The system provides a confidence score and a modern, responsive UI using Flask and Bootstrap.

# Key Features:
>classifies news articles as real or fake
>Displays a confidance percentage for each prediction
>Modern responsive interface using bootstrap
>Uses Naive Bayes with TF-TDF for fast and accurate predictions
>Ready to run locally aor deploy to a server

# Project Structure:
Fake-news-detection/
|-app.py
|model/
|  |-fake_news_model.pkl
|  |-vectorization.pkl
|templates/
|  |-index.html
|-static/
|  |-style.css
|-data/
|  |-Fake.csv
|  |-True.csv
|-requirements.txt
|-README.md

#Installation:
1. Clone the repository

2. Create a vertual environment:
python -m venv venv
venv\Scripts\activate

3. install dependencies:
pip install -r requirements.txt

4. download NLTK:

import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# How to use:
1. Start the Flask app:

python app.py

2. Open a web browser and go to:

http://127.0.0.1:5000/

3. Paste the news article text into the textbox and click Check News.

4. View the prediction and confidence score.

# Dataset

The system uses two datasets:

Fake news → Fake.csv

Real news → True.csv
from kaggle

# Machine Learning Model

>Algorithm: Multinomial Naive Bayes

>Features: TF-IDF vectorization of text

>Accuracy: ~92–93%

# Screenshots:
![alt text](image.png)

