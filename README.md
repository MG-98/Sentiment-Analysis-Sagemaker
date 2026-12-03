# Sentiment Analysis Web App on AWS SageMaker

An end-to-end ML deployment. A PyTorch LSTM is trained on IMDb movie reviews with **AWS SageMaker** and deployed as a real-time endpoint. A simple web page then classifies any review the user types as positive or negative.

![Web app architecture](Web%20App%20Diagram.svg)

*Web page → API Gateway → Lambda → SageMaker endpoint (LSTM) → "POSITIVE" / "NEGATIVE".*

## Results

All numbers come from the saved outputs of [`SageMaker Project.ipynb`](SageMaker%20Project.ipynb).

| Evaluation | Accuracy |
|---|---|
| Full IMDb test set, 25,000 reviews, batch inference on the endpoint | **84.6%** |
| 500 raw test reviews (250 positive, 250 negative) sent as plain text to the deployed endpoint | **85.2%** |
| XGBoost baseline on bag-of-words features (earlier course exercise) | 85.7% |

Example predictions from the web app:

| Review typed into the web app | Prediction |
|---|---|
| "I think it was great to watch such a movie!" | POSITIVE ✅ |
| "I am so disappointed with this movie" | NEGATIVE ✅ |
| "I am not sure, but I didn't like it so much" | POSITIVE ❌ |

The last example fails because the model doesn't handle negation and hedging well ("not sure", "didn't like").

## Pipeline

1. **Pre-processing.** HTML tags are removed, the text is lower-cased and tokenized, stop words are dropped, and words are reduced to their stems (Porter stemmer, NLTK). Each review becomes a list of word stems.
2. **Encoding.** A vocabulary of the 5,000 most frequent stems is built. Rarer words map to an "infrequent" token. Every review is padded or truncated to 500 tokens, and its true length is stored alongside.
3. **Training on SageMaker.** The data is uploaded to S3. A PyTorch `Estimator` runs [`train/train.py`](train/train.py) on an `ml.p3.2xlarge` GPU instance for 10 epochs; the training job took 114 seconds. The final training loss (binary cross-entropy) was 0.30.
4. **Model.** [`train/model.py`](train/model.py): Embedding (32) → LSTM (hidden 200) → Linear → Sigmoid. The output is read at each review's last real token, not at the padding.
5. **Serving.** [`serve/predict.py`](serve/predict.py) is a custom inference script that takes a raw review string, applies the same pre-processing and returns 0 or 1. It is deployed as a SageMaker endpoint.
6. **Web app.** An AWS Lambda function calls the endpoint, and API Gateway exposes the Lambda as a public REST API. The static page in [`website/`](website) sends the user's review to that API.

## Repository structure

```
SageMaker Project.ipynb   end-to-end notebook: data, training job, deployment, evaluation
train/                    training script and LSTM model (runs inside the SageMaker container)
serve/                    inference script used by the deployed endpoint
website/                  static HTML front end
Web App Diagram.svg       architecture diagram
```

## Tech stack

Python · PyTorch · AWS SageMaker (training jobs, endpoints) · AWS Lambda · API Gateway · S3 · NLTK · BeautifulSoup · scikit-learn · pandas

*Built in 2021 as a project for the Udacity Deep Learning Nanodegree.*
