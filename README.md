# IMDB Sentiment Analysis: from TF-IDF to Transformers

A learning project comparing seven models that classify movie reviews as positive or negative.

## Data
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), balanced classes, split 70 / 15 / 15 (train / validation / test).

## Results

| Model | Validation accuracy |
|---|---|
| DistilBERT (fine-tuned) | **91.7%** |
| TF-IDF + logistic regression | 90.2% |
| BiLSTM + word2vec | 89.7% |
| Transformer from scratch | 87.5% |
| TF-IDF + naive Bayes | 87.1% |
| FNN + averaged word2vec | 83.1% |
| BiRNN + word2vec | 72.1% |

The best model on validation, DistilBERT, reaches **92.2% accuracy** and **0.975 ROC AUC** on the test set.

## Takeaways
- A simple TF-IDF baseline is hard to beat: it outperforms the LSTM and the transformer trained from scratch.
- Fine-tuning a pretrained model gives the best score, at a much higher training cost.

## Run it
Open `study-clean.ipynb` on Kaggle with a GPU, attach the dataset above and run all cells.

**Stack:** Python, PyTorch, scikit-learn, gensim, NLTK, Hugging Face Transformers
