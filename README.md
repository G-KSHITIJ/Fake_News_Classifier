# Fake News Classifier using NLP

Classifies new articles as Fake or Factual using TF-IDF + Logistic Regression.

## Pipeline
Lowercasing -> Tokenization -> Stopwords removal -> Lemmatization -> TF-IDF -> Model

## Results

| Model               | Test accuracy | CV mean accuracy | CV std  |
|---                  |---            |---               |---      |
| Logistic Regression | 95.0%         | 89.4%            | 0.053   |
| Naive Bayes         | 95.0%         | 87.3%            | 0.059   |
| SVM (LinearSVC)     | 97.5%         | 91.4%            | 0.039   |

- Test accuracy is measured on a held-out set of 40 articles (80/20 stratified split).
- CV is 5-fold cross-validation using a scikit-learn `Pipeline`, so TF-IDF is fitted only on each fold's training data (no data leakage).
- VM performed best** and was saved as the final model.
- 
## Limitations

- Small dataset (198 articles)
- Source words like "reuters" caused shortcut learning, so they were removed
- Topic bias: the fake articles are mostly about US politics, so the model may not generalize to other topics or years.
- Model relies on word patterns, not real fact-checking

## Tech Stack

Python, pandas, NumPy, NLTK, scikit-learn, joblib, Google Colab

## How to Run

1. Open `News_Classifier.ipynb` in Google Colab.
2. Upload the dataset (`fake_new_data.csv`) to your Google Drive and update the file path in the notebook.
3. Run all cells (**Runtime → Run all**).

The trained pipeline (TF-IDF + SVM) is saved as `svm_pipeline.pkl`.

## Files
- News_Classifier.ipynb: main Notebook
- fake_news_data.csv: dataset
- model_svm.pkl, model_LR.pkl, vectorizer.pkl: saved model and vectorizer

## Note
This is the first project of ML + NLP - Very basic ones does not includes the main steps of the NLP. Working on the next one that focuses mainly on NLP steps.
