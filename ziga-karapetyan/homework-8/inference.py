import os
import json
from gensim import corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess
from pathlib import Path
MODELS_DIR = Path(__file__).parent / "models"   

#Same preprocessing as in train_lda.py
def preprocess(text):
    tokens = simple_preprocess(text)   #tokenize + lowercase
    tokens = [t for t in tokens if t not in STOPWORDS]  #remove gensim stopwords
    tokens = [t for t in tokens if len(t) >= 3]       #keep words with 3+ characters
    return tokens

#Load the model, dictionary and topic labels
try:
    lda_model = LdaModel.load(str(MODELS_DIR / "lda_model"))
    dictionary = corpora.Dictionary.load(str(MODELS_DIR / "dictionary.dict"))
except FileNotFoundError:
    print("Error: model not found. Run train_lda.py first!")
    exit()

try:
    with open(str(MODELS_DIR / "topic_labels.json"), "r", encoding="utf-8") as f:
        labels = json.load(f)
except FileNotFoundError:
    print("No topic_labels.json found, using default names.")
    labels = {}


def topic_name(topic_id):
    return labels.get(str(topic_id), f"Topic {topic_id}")


#Classification function: returns the top 3 topics with probabilities
def classify(text):
    tokens = preprocess(text)   #preprocess
    bow = dictionary.doc2bow(tokens) #Bag-of-Words
    topics = lda_model.get_document_topics(bow, minimum_probability=0)  #topic distribution
    topics = sorted(topics, key=lambda x: x[1], reverse=True)
    return topics[:3]


def show_result(text):
    print("\nDocument preview:", text[:100] + ("..." if len(text) > 100 else ""))
    for topic_id, prob in classify(text):
        top_words = [word for word, p in lda_model.show_topic(topic_id, topn=5)]
        print(f"  {topic_name(topic_id):<20} {prob * 100:5.1f}%   top words: {', '.join(top_words)}")


#Mode 1: summary of all loaded topics
print("Loaded topics:")
for topic_id in range(lda_model.num_topics):
    top_words = [word for word, p in lda_model.show_topic(topic_id, topn=5)]
    print(f"  {topic_id}: {topic_name(topic_id):<20} ({', '.join(top_words)})")

#Mode 2: classify the 5 sample documents
samples = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team published their findings in Nature journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]

print("\n" + "=" * 60)
print("Classifying sample documents")
print("=" * 60)
for i, sample in enumerate(samples, 1):
    print(f"\nSample {i}:")
    show_result(sample)