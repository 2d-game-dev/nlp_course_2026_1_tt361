import os
import json
from gensim import corpora
from gensim.models import LdaModel
from pathlib import Path
MODELS_DIR = Path(__file__).parent / "models"   

#Step 1: Load the trained model and dictionary
try:
    lda_model = LdaModel.load(str(MODELS_DIR / "lda_model"))
    dictionary = corpora.Dictionary.load(str(MODELS_DIR / "dictionary.dict"))
except FileNotFoundError:
    print("Error: model not found. Run train_lda.py first!")
    exit()

labels = {}

#Step 2: Show each topic with its top 20 words and ask for a name
for topic_id in range(lda_model.num_topics):
    print("\n" + "=" * 50)
    print(f"Topic {topic_id} - top 20 words:")
    for word, prob in lda_model.show_topic(topic_id, topn=20):
        print(f"  {word:<15} {prob:.4f}")

    default_name = f"Topic {topic_id}"
    name = input(f"\nName for topic {topic_id} (press Enter to keep '{default_name}'): ").strip()
    if name == "":
        name = default_name
    labels[str(topic_id)] = name #JSON keys must be strings

#Step 3: Save the labels to a JSON file
with open(str(MODELS_DIR / "topic_labels.json"), "w", encoding="utf-8") as f:
    json.dump(labels, f, indent=4)
print("\nLabels saved to models/topic_labels.json")

#Step 4: Final summary
print("\nSummary of topics:")
for topic_id in range(lda_model.num_topics):
    top_words = [word for word, prob in lda_model.show_topic(topic_id, topn=5)]
    print(f"  Topic {topic_id}: {labels[str(topic_id)]}  ({', '.join(top_words)})")