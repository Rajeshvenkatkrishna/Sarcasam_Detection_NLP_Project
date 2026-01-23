# ================================
# Sarcasm Detection with Voice Assistant
# Confidence-aware + BERT suggestion
# ================================

# ----------- Imports ------------
import pandas as pd
import re
import speech_recognition as sr
import pyttsx3

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# ----------- Text to Speech ------------
engine = pyttsx3.init()
engine.setProperty('rate', 170)

def speak(text):
    print("Assistant:", text)
    engine.say(text)
    engine.runAndWait()

# ----------- Load Dataset ------------
data = pd.read_json("Sarcasm_Headlines_Dataset.json", lines=True)
data = data[['headline', 'is_sarcastic']]
speak(f"Dataset loaded with {data.shape[0]} records")

# ----------- Text Cleaning ------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data['headline'] = data['headline'].apply(clean_text)

# ----------- Train-Test Split ------------
X = data['headline']
y = data['is_sarcastic']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------- TF-IDF Vectorization ------------
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=30000,
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.9
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ================================
# MODEL 1: Logistic Regression
# ================================

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)

y_pred_lr = lr_model.predict(X_test_tfidf)

print("\n--- Logistic Regression Report ---")
print(classification_report(y_test, y_pred_lr))

# ----------- Confusion Matrix ------------
cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_lr, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ================================
# MODEL 2: Naive Bayes (Comparison)
# ================================

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
y_pred_nb = nb_model.predict(X_test_tfidf)

# ----------- Model Comparison ------------
metrics_df = pd.DataFrame({
    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_nb)
    ],
    "Precision": [
        precision_score(y_test, y_pred_lr),
        precision_score(y_test, y_pred_nb)
    ],
    "Recall": [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_nb)
    ],
    "F1 Score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_nb)
    ]
}, index=["Logistic Regression", "Naive Bayes"])

metrics_df.plot(kind="bar", figsize=(10, 6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.show()

# ================================
# CONFIDENCE-BASED PREDICTION
# ================================

CONFIDENCE_THRESHOLD = 0.75

def predict_sarcasm(sentence):
    sentence = clean_text(sentence)
    vector = tfidf.transform([sentence])

    probs = lr_model.predict_proba(vector)[0]
    predicted_class = probs.argmax()
    confidence = probs[predicted_class]

    if confidence < CONFIDENCE_THRESHOLD:
        result = (
            "I am not confident about this prediction. "
            "Please use a BERT model for a more accurate result."
        )
    else:
        label = "Sarcastic" if predicted_class == 1 else "Not Sarcastic"
        result = f"The sentence is {label} with confidence {confidence:.2f}"

    speak(result)
    return result

# ================================
# SPEECH TO TEXT
# ================================

def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        speak("I am listening")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        speak(f"You said {text}")
        return text
    except sr.UnknownValueError:
        speak("Sorry, I could not understand")
        return None
    except sr.RequestError:
        speak("Speech service error")
        return None

# ================================
# VOICE SARCASTIC ASSISTANT
# ================================

def voice_sarcasm_assistant():
    speak("Say a sentence and I will detect sarcasm")
    sentence = listen()
    if sentence:
        predict_sarcasm(sentence)

# ================================
# MAIN PROGRAM
# ================================

speak("Choose mode. Press one for text input or two for voice input")
print("\n1 - Text Input")
print("2 - Voice Input")

choice = input("Enter choice (1 or 2): ")

if choice == "1":
    speak("Text input mode activated")
    while True:
        text = input("\nEnter sentence (type exit to stop): ")
        if text.lower() == "exit":
            speak("Exiting text input mode")
            break
        predict_sarcasm(text)

elif choice == "2":
    speak("Voice input mode activated")
    while True:
        voice_sarcasm_assistant()
        speak("Do you want to try again?")
        again = input("Try again? (y or n): ")
        if again.lower() != "y":
            speak("Exiting voice mode")
            break

else:
    speak("Invalid choice")
