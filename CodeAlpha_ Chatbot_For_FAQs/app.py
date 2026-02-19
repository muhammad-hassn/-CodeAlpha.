import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import gradio as gr

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# ----------------------------
# Create FAQ Dataset
# ----------------------------

faq_data = {
    "question": [
        "What is your return policy?",
        "How can I track my order?",
        "Do you offer international shipping?",
        "How can I contact customer support?",
        "What payment methods do you accept?"
    ],
    "answer": [
        "You can return items within 30 days of purchase.",
        "You can track your order using the tracking link sent to your email.",
        "Yes, we offer international shipping to selected countries.",
        "You can contact support via email or phone.",
        "We accept credit cards, debit cards, and PayPal."
    ]
}

df = pd.DataFrame(faq_data)

# ----------------------------
# Text Preprocessing
# ----------------------------

stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalnum()]
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df["processed_question"] = df["question"].apply(preprocess)

# ----------------------------
# Vectorization
# ----------------------------

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(df["processed_question"])

# ----------------------------
# Chatbot Logic
# ----------------------------

def get_response(user_input):

    user_input_lower = user_input.lower()

    # Greetings
    if user_input_lower in ["hi", "hello", "hey"]:
        return "Hello! How can I help you today?"

    if "thank" in user_input_lower:
        return "You're welcome! 😊"

    if user_input_lower == "bye":
        return "Goodbye! Have a nice day!"

    # FAQ Matching
    processed_input = preprocess(user_input)
    user_vector = vectorizer.transform([processed_input])

    similarities = cosine_similarity(user_vector, faq_vectors)
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score < 0.3:
        return "Sorry, I don't understand your question."

    return df.iloc[best_match_index]["answer"]

# ----------------------------
# Gradio Interface
# ----------------------------

interface = gr.Interface(
    fn=get_response,
    inputs=gr.Textbox(placeholder="Ask your question here..."),
    outputs="text",
    title="FAQ Chatbot",
    description="Simple NLP-based FAQ chatbot using TF-IDF and Cosine Similarity"
)

interface.launch()
