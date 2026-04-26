import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
import random
import os

# Download requirements
nltk.download('punkt')
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

# --- 1. MERGE JSON DATASETS ---
import glob

# Collect all intent files starting with 'data'
data_files = glob.glob('data*.json')
merged_intents = {"intents": []}

print(f"Found {len(data_files)} data files. Starting merge...")

for file in data_files:
    # Safety check: don't merge the master file itself if it matches the pattern
    if "master" in file.lower():
        continue
        
    if os.path.exists(file):
        with open(file, 'r', encoding='utf-8') as f:
            try:
                content = json.load(f)
                merged_intents["intents"].extend(content["intents"])
                print(f"  [+] Merged: {file}")
            except Exception as e:
                print(f"  [!] Error reading {file}: {e}")

# Save the consolidated dataset
with open('master_data.json', 'w', encoding='utf-8') as f:
    json.dump(merged_intents, f, indent=4)
print(f"Consolidated data saved to master_data.json ({len(merged_intents['intents'])} total intents)")

# --- 2. PRE-PROCESS DATA ---
words = []
classes = []
documents = []
ignore_letters = ['!', '?', ',', '.']

for intent in merged_intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_letters]
words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# --- 3. CREATE TRAINING DATA ---
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    word_patterns = [lemmatizer.lemmatize(word.lower()) for word in doc[0]]
    for word in words:
        bag.append(1) if word in word_patterns else bag.append(0)
    
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training, dtype=object)

train_x = list(training[:, 0])
train_y = list(training[:, 1])

# --- 4. BUILD & TRAIN MODEL ---
model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(train_y[0]), activation='softmax'))

sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

print("Starting Training...")
model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1)
model.save('chatbot_model.h5')
print("Model Saved Successfully!")