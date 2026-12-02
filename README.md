# Banking Intent Chatbot

A small chatbot that finds out what a customer is asking about and
replies. Built with scikit-learn and Flask.

## Dataset
Banking77 from Hugging Face:
https://huggingface.co/datasets/PolyAI/banking77
I used 8 of the 77 intents: card_arrival, lost_or_stolen_card,
exchange_rate, pin_blocked, top_up_failed, get_physical_card,
card_payment_fee_charged and cash_withdrawal_charge.

## What I did
1. Cleaned the data (missing values, duplicates, types, outliers)
2. Trained a TF-IDF + Logistic Regression intent classifier
3. Wrote a reply for each intent and added simple dialogue rules
   (greetings, goodbyes, and a fallback when the model is not sure)
4. Served the bot with a Flask API

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 0.943 |
| Macro F1 | 0.943 |

Tested on 318 messages the model had never seen.

![Intent balance](intent_balance.png)
![Confusion matrix](confusion_matrix.png)
![F1 per intent](f1_per_intent.png)
![API test](api_test.png)

## Insights
- The model got 94.3% accuracy and 0.943 macro F1 on 318 test messages.
- exchange_rate did best (40 of 40 right). pin_blocked did worst (34 of 40).
- The model mixed up pin_blocked and get_physical_card the most, because
  both topics use similar words.
- The bot asks the user to rephrase when the model is less than 40% sure.
  A test message asking for a joke got the fallback reply.
- Limits: only 8 intents, fixed replies, and a small test set.

## How to run
pip install -r requirements.txt
python app.py

Then send a POST request to http://127.0.0.1:5000/chat with
{"message": "I lost my card"}

## Files
- chatbot_intent.ipynb: the full notebook
- app.py: the Flask API
- intents.json: intents, sample sentences and replies
- model.joblib: the trained model
