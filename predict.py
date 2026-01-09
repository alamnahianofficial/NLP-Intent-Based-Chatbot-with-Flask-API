import json
import pickle
import random
import re

from ai_fallback import ai_answer

# load trained model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# load intents
with open("data/intents.json", "r") as f:
    intents = json.load(f)

# clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return text.strip()

# predict intent
def predict_intent(text, threshold=0.25):
    text = clean_text(text)
    X = vectorizer.transform([text])
    probs = model.predict_proba(X)[0]

    if max(probs) < threshold:
        return None

    return model.classes_[probs.argmax()]

# get response from intent
def get_bot_response(intent):
    if intent is None:
        return "Sorry, I didn't understand that."

    for intent_data in intents["intents"]:
        if intent_data["tag"] == intent:
            return random.choice(intent_data["responses"])

    return "Sorry, something went wrong."

# main response function (used by Flask & terminal)
def get_response(user_input):
    intent = predict_intent(user_input)

    if intent is None:
        return ai_answer(user_input)

    return get_bot_response(intent)

# terminal mode
if __name__ == "__main__":
    print("Chatbot is running. Type 'quit' to stop.")
    while True:
        user = input("You: ")
        if user.lower() == "quit":
            break
        print("Bot:", get_response(user))
