# Fake News Classifier using NLP

Classifies new articles as Fake or Factual using TF-IDF + Logistic Regression.

## Steps 
1. Text cleaning: (lowercase, URL removal, stopwords, source-word removal.
2. TF-IDF: vectorization (5000 features)
3. Model Training: Logistic Regression and SVM (Final model using LR)
4. Evaluation: accuracy, classification score and 5-fold cross validation

## Results

- Test accuracy: 92.5%
- Cross-validation: 90.4%

## Limitations

- Small dataset (198 articles)
- Source words like "reuters" caused shortcut learning, so they were removed
- Model relies on word patterns, not real fact-checking

## Files
- News_Classifier.ipynb: main Notebook
- fake_news_data.csv: dataset
- model_LR.pkl, vectorizer.pkl: saved model and vectorizer

## Note
This is the first project of ML + NLP - Very basic ones does not includes the main steps of the NLP. Working on the next one that focuses mainly on NLP steps.
