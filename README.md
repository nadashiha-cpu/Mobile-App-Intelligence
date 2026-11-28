# Mobile App Intelligence – Dynamic Early Warning System

## Project Overview
Mobile App Intelligence is a Python-based application designed to monitor mobile app reviews, identify critical user complaints, and compare competing applications.

The system collects reviews from Google Play, analyzes user feedback, and applies machine learning models to detect potentially critical reviews.

## Main Features
- Dynamic search for mobile applications.
- Collection and analysis of Google Play reviews.
- Comparison between a main application and its competitors.
- Text cleaning and feature engineering.
- Critical review detection using Machine Learning.
- Comparison of Logistic Regression and Random Forest models.
- Interactive dashboard built with Streamlit.
- Executive reports and recommendations using Google Gemini.
- Export of analysis results.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Google Play Scraper
- Streamlit
- Google Gemini API
- Matplotlib and Seaborn

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Security
API keys and sensitive credentials must be stored securely using environment variables or Streamlit Secrets. They must never be committed to GitHub.

## Project Status
Under development.