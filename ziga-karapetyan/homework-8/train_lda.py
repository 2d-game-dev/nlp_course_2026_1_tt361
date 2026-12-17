import os
from sklearn.datasets import fetch_20newsgroups
from gensim import corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess
from pathlib import Path
MODELS_DIR = Path(__file__).parent / "models"   

def preprocess(text):
    tokens = simple_preprocess(text)   #tokenize + lowercase
    tokens = [t for t in tokens if t not in STOPWORDS]  #remove gensim stopwords
    tokens = [t for t in tokens if len(t) >= 3]       #keep words with 3+ characters
    return tokens


#Step 1: Load the dataset (first 1000 training documents, no headers/footers/quotes)
newsgroups = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
documents = newsgroups.data[:1000]
print("Documents loaded:", len(documents))

#Step 2: Preprocess all documents
texts = [preprocess(doc) for doc in documents]

#Step 3: Create the dictionary and filter rare and common words
dictionary = corpora.Dictionary(texts)
print("Dictionary size before filtering:", len(dictionary))
dictionary.filter_extremes(no_below=5, no_above=0.5)  #<5 documents or >50% of documents
print("Dictionary size after filtering:", len(dictionary))

#Step 4: Convert documents to Bag-of-Words
corpus = [dictionary.doc2bow(text) for text in texts]

#Step 5: Train the LDA model
lda_model = LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=10,     
    passes=15,         
    alpha="auto",      
    eta="auto",       
    random_state=42,    #same result every run
)

#Step 6: Save the model and the dictionary in the "models" folder
os.makedirs(MODELS_DIR, exist_ok=True)
lda_model.save(str(MODELS_DIR / "lda_model"))
dictionary.save(str(MODELS_DIR / "dictionary.dict"))
print("Model and dictionary saved in the 'models' folder")

#Step 7: Print the topics with their top 15 words
print("\nDiscovered topics:")
for topic_id in range(lda_model.num_topics):
    words = lda_model.show_topic(topic_id, topn=15)
    print(f"\nTopic {topic_id}:")
    print("  " + ", ".join(word for word, prob in words))