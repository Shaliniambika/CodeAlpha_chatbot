import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# FAQ DATA
# ----------------------------

faqs = {
    "What are the admission requirements?":
        "You need to submit your academic transcripts and entrance exam scores.",

    "What is the application deadline?":
        "The application deadline is 30th June.",

    "How can I apply for admission?":
        "You can apply online through our official website.",

    "Is there any entrance exam?":
        "Yes, you must appear for the entrance exam conducted by the university.",

    "What courses are offered?":
        "We offer engineering, arts, commerce, and science courses."
}

questions = list(faqs.keys())
answers = list(faqs.values())

# ----------------------------
# SIMPLE PREPROCESSING
# ----------------------------

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# ----------------------------
# CHATBOT FUNCTION
# ----------------------------

def chatbot_response(user_input):
    processed_input = preprocess(user_input)
    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, faq_vectors)
    best_match_index = np.argmax(similarity)

    if similarity[0][best_match_index] < 0.2:
        return "Sorry, I couldn't understand your question."

    return answers[best_match_index]

# ----------------------------
# CHAT LOOP
# ----------------------------

print("🤖 FAQ Chatbot (type 'exit' to stop)")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    response = chatbot_response(user_input)
    print("Chatbot:", response)
