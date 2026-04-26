import os
import sys
import json
import pickle
import numpy as np
import random
import nltk
import webview
import threading
from flask import Flask, render_template, request, jsonify
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

app = Flask(__name__)
lemmatizer = WordNetLemmatizer()

def get_path(rel_path):
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, rel_path)

# Load everything from the freshly trained files
intents = json.loads(open(get_path('master_data.json')).read())
words = pickle.load(open(get_path('words.pkl'), 'rb'))
classes = pickle.load(open(get_path('classes.pkl'), 'rb'))
model = load_model(get_path('chatbot_model.h5'))

def predict_class(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(w.lower()) for w in sentence_words]
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s: bag[i] = 1
    
    res = model.predict(np.array([bag]), verbose=0)[0]
    results = [[i, r] for i, r in enumerate(res) if r > 0.25]
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

@app.route("/")
def index(): 
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        msg = data.get("msg")
        ints = predict_class(msg)
        if not ints: return jsonify({"response": "I'm not sure. Can you rephrase?"})
        
        tag = ints[0]['intent']
        for i in intents['intents']:
            if i['tag'] == tag:
                return jsonify({"response": random.choice(i['responses']), "tag": tag})
    except:
        return jsonify({"response": "My brain encountered an error!"})

def start_flask():
    app.run(host='127.0.0.1', port=5000, debug=False)

if __name__ == "__main__":
    threading.Thread(target=start_flask, daemon=True).start()
    webview.create_window('SCSVMV Intelligence', 'http://127.0.0.1:5000', width=1100, height=850, resizable=True)
    webview.start()