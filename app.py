import re, json, joblib
from flask import Flask, request, jsonify

app = Flask(__name__)
model = joblib.load("model.joblib")
intents = {i["tag"]: i["response"] for i in json.load(open("intents.json"))}

def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

@app.route("/")
def home():
    return jsonify({"status": "chatbot running"})

@app.route("/chat", methods=["POST"])
def chat():
    message = (request.get_json(silent=True) or {}).get("message", "")
    text = clean_text(message)
    if not text:
        return jsonify({"error": "send a message"}), 400
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    intent, conf = model.classes_[best], float(probs[best])
    if conf < 0.4:
        return jsonify({"intent": "fallback", "confidence": round(conf, 3),
                        "reply": "Sorry, I did not understand. Can you rephrase?"})
    return jsonify({"intent": intent, "confidence": round(conf, 3), "reply": intents[intent]})

if __name__ == "__main__":
    app.run(port=5000)
