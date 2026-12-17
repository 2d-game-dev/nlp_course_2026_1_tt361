import re
from pathlib import Path
from collections import Counter
from gensim.models import Word2Vec

BASE_DIR = Path(__file__).parent    
DATA_DIR = BASE_DIR / "ilur-news-corpus" / "train"
CATEGORIES = ["accidents", "culture", "economy", "politics", "society", "sport", "weather"]

#Step 1: Read all UTF-8 text files from the 7 categories
texts = []
for category in CATEGORIES:
    folder = DATA_DIR / category
    if not folder.exists():
        print("Folder not found:", folder)
        continue
    for file in folder.glob("*.txt"):
        try:
            texts.append(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            print("Could not read", file, ":", e)

print("Files read:", len(texts))
if len(texts) == 0:
    print("No data found. Put the 'ilur-news-corpus' folder next to this script.")
    exit()


#Step 2: Clean one text and return a list of sentences (each sentence = list of words)
def clean_text(text):
    #Normalize Armenian characters
    text = text.lower()           
    text = text.replace("և", "եւ")
    text = re.sub("[՛՜՞՚՟\u00ad]", "", text) #marks inside words + soft hyphen
    text = text.replace("՝", " ").replace("`", " ")

    #Handle dates and times, then remove numbers
    text = re.sub(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", " ", text)  #dates: 24.01.2013
    text = re.sub(r"\d{1,2}:\d{2}", " ", text)                   #times: 10:30
    text = re.sub(r"\d+([.,/]\d+)*(-[ա-ֆ]+)?", " ", text)       #numbers: 2013, 3.5, 14-ին

    #Split into sentences (Armenian full stop ։ or :, plus . ! ? … and new lines)
    sentences = []
    for sentence in re.split(r"[։:.!?…\n]+", text):
        #Tokenize: keep only Armenian words, punctuation is dropped
        words = re.findall(r"[ա-ֆ]+", sentence)
        if len(words) > 1:
            sentences.append(words)
    return sentences


sentences = []
for text in texts:
    sentences.extend(clean_text(text))

#Step 3: Remove rare words (frequency < 5)
counts = Counter(word for sentence in sentences for word in sentence)
sentences = [[w for w in s if counts[w] >= 5] for s in sentences]
sentences = [s for s in sentences if len(s) > 1]

print("Sentences:", len(sentences))
print("Example sentence:", sentences[0])

#Step 4: Train Word2Vec (Skip-gram + Negative sampling)
print("Training... (this takes a few minutes)")
model = Word2Vec(
    sentences=sentences,
    vector_size=300,   
    window=5,          
    negative=15,      
    epochs=20,        
    sg=1,              
    hs=0,             
    min_count=5,    
    workers=4,
)
print("Vocabulary size:", len(model.wv))

#Step 5: Save the model next to the script
model.save(str(BASE_DIR / "armenian_word2vec.model"))
print("Model saved: armenian_word2vec.model")

#Step 6: Test the model - most similar words
for word in ["երեւան", "ֆուտբոլի", "կառավարության", "եղանակ", "դրամ", "թատրոն"]:
    if word in model.wv:
        print("\nMost similar to", word + ":")
        for similar, score in model.wv.most_similar(word, topn=5):
            print(f"  {similar}  {score:.3f}")
    else:
        print("\n" + word, "is not in the vocabulary")