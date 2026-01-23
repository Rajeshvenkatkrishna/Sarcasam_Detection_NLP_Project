import pandas as pd
import re
import urllib.request
import speech_recognition as sr
import pyttsx3

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import accuracy_score

# ------------------------------------------
# Download Dataset
# ------------------------------------------
url = "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json"
urllib.request.urlretrieve(url, "Sarcasm_Headlines_Dataset.json")

# ------------------------------------------
# Load Dataset
# ------------------------------------------
data = pd.read_json("Sarcasm_Headlines_Dataset.json", lines=True)
data = data[['headline', 'is_sarcastic']]

# ------------------------------------------
# Text Cleaning
# ------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data['headline'] = data['headline'].apply(clean_text)

# ------------------------------------------
# Train-Test Split
# ------------------------------------------
X = data['headline']
y = data['is_sarcastic']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------
# TF-IDF Feature Extraction
# ------------------------------------------
word_tfidf = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 3),
    max_features=20000,
    sublinear_tf=True
)

char_tfidf = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3, 5),
    min_df=3,
    sublinear_tf=True
)

vectorizer = FeatureUnion([
    ("word", word_tfidf),
    ("char", char_tfidf)
])

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ------------------------------------------
# Model Training
# ------------------------------------------
model = LinearSVC(C=1.8, class_weight='balanced', max_iter=6000)
model.fit(X_train_vec, y_train)

# ------------------------------------------
# Evaluation
# ------------------------------------------
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# ------------------------------------------
# Prediction Function
# ------------------------------------------
def predict_sarcasm(sentence):
    sentence = clean_text(sentence)
    vector = vectorizer.transform([sentence])
    return "Sarcastic" if model.predict(vector)[0] == 1 else "Not Sarcastic"

# ------------------------------------------
# Text-to-Speech Setup
# ------------------------------------------
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ------------------------------------------
# Speech Recognition
# ------------------------------------------
def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print(" Listening...")
        speak("I am listening")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        print("🗣️ You said:", text)
        return text
    except sr.UnknownValueError:
        speak("Sorry, I did not understand")
        return None
    except sr.RequestError:
        speak("Speech service is unavailable")
        return None

# ------------------------------------------
# Voice Sarcasm Assistant
# ------------------------------------------
def voice_sarcasm_assistant():
    speak("Say a sentence and I will detect sarcasm. Say exit to stop.")

    while True:
        sentence = listen()

        if sentence is None:
            continue

        if sentence.lower() == "exit":
            print("Exiting program...")
            speak("Exiting sarcasm detector. Goodbye.")
            break

        result = predict_sarcasm(sentence)
        print("Prediction:", result)
        speak("The sentence is " + result)

# ------------------------------------------
# Start Assistant
# ------------------------------------------
voice_sarcasm_assistant()
