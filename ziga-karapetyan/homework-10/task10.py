import re
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import nltk
from gensim.models import Word2Vec, FastText, KeyedVectors

BASE_DIR = Path(__file__).parent      
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


VECTOR_SIZE = 100
WINDOW = 5
LEARNING_RATE = 0.05
EPOCHS = 10
MIN_COUNT = 1


#Task 1.1: Data preparation (all Brown sentences + Groups 1-6)
try:
    nltk.data.find("corpora/brown")
except LookupError:
    nltk.download("brown")
from nltk.corpus import brown

#Groups 1-6: sentences added by hand, so the test words appear in the training data.
#The OOV words (teachable, unteacher, supercomputer, miscomputation, unnaturally) are NOT used here.
groups = {
    "Group 1 (teach)": [
        "the teacher was teaching the class how to teach grammar",
        "he teaches physics and she teaches chemistry",
        "every teacher enjoys teaching curious students",
    ],
    "Group 2 (compute)": [
        "the computer will compute the answer quickly",
        "the computation was computed on a fast computer",
        "computational tools make each computation easier",
    ],
    "Group 3 (natural)": [
        "the natural light filled the room",
        "children learn to speak naturally and in a natural way",
    ],
    "Group 4 (unteachable)": [
        "the old teacher thought the topic was unteachable",
        "no student is unteachable for a patient teacher",
    ],
    "Group 5 (recomputation)": [
        "a recomputation of the computation found an error",
        "the recomputation confirmed the first computation",
    ],
    "Group 6 (unnaturalness)": [
        "the unnaturalness of his smile did not look natural",
        "she felt the unnaturalness of the natural scene",
    ],
}


def tokenize(sentence):    
    return [w.lower() for w in sentence if w.isalpha()]


sentences = [tokenize(s) for s in brown.sents()]
for group in groups.values():
    for s in group:
        sentences.append(tokenize(s.split()))
sentences = [s for s in sentences if s]
print("Sentences:", len(sentences))


#Word2Vec and FastText (same data and parameters as the previous assignment)
print("\nTraining Word2Vec...")
w2v = Word2Vec(sentences, vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
               epochs=EPOCHS, sg=1, seed=42)
w2v.save(str(MODELS_DIR / "word2vec.model"))

print("Training FastText...")
fasttext = FastText(sentences, vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
                    epochs=EPOCHS, sg=1, seed=42, min_n=3, max_n=6)
fasttext.save(str(MODELS_DIR / "fasttext.model"))


#Task 1.2: Train GloVe
def train_glove_library():    
    from glove import Corpus, Glove
    corpus = Corpus()
    corpus.fit(sentences, window=WINDOW)
    model = Glove(no_components=VECTOR_SIZE, learning_rate=LEARNING_RATE)
    model.fit(corpus.matrix, epochs=EPOCHS, no_threads=4)
    model.add_dictionary(corpus.dictionary)
    words = sorted(corpus.dictionary, key=corpus.dictionary.get)
    return words, model.word_vectors


def train_glove_numpy():    
    #Step 1: vocabulary (min_count = 1 -> every word)
    counts = defaultdict(int)
    for s in sentences:
        for w in s:
            counts[w] += 1
    words = [w for w in counts if counts[w] >= MIN_COUNT]
    word_id = {w: i for i, w in enumerate(words)}
    V = len(words)

    #Step 2: co-occurrence matrix X (window 5, closer words count more: 1/distance)
    cooc = defaultdict(float)
    for s in sentences:
        ids = [word_id[w] for w in s if w in word_id]
        for pos in range(len(ids)):
            for dist in range(1, WINDOW + 1):
                if pos + dist >= len(ids):
                    break
                a, b = ids[pos], ids[pos + dist]
                cooc[(a, b)] += 1.0 / dist
                cooc[(b, a)] += 1.0 / dist
    pairs = np.array(list(cooc.keys()))
    rows, cols = pairs[:, 0], pairs[:, 1]
    X = np.array(list(cooc.values()))
    print("  vocabulary:", V, " co-occurrence pairs:", len(X))

    #Step 3: minimize  f(X_ij) * (w_i . c_j + b_i + b_j - log X_ij)^2  with AdaGrad
    rng = np.random.default_rng(42)
    W = rng.uniform(-0.5, 0.5, (V, VECTOR_SIZE)) / VECTOR_SIZE   #word vectors
    C = rng.uniform(-0.5, 0.5, (V, VECTOR_SIZE)) / VECTOR_SIZE   #context vectors
    bw, bc = np.zeros(V), np.zeros(V)                            #biases
    gW, gC, gbw, gbc = np.ones_like(W), np.ones_like(C), np.ones(V), np.ones(V)  #AdaGrad sums
    log_x = np.log(X)
    f = np.minimum(1.0, (X / 100.0) ** 0.75)    #weighting function f(x)

    batch = 2048
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X))
        total_loss = 0.0
        for start in range(0, len(X), batch):
            k = order[start:start + batch]
            i, j = rows[k], cols[k]
            diff = np.sum(W[i] * C[j], axis=1) + bw[i] + bc[j] - log_x[k]
            total_loss += np.sum(f[k] * diff ** 2) / 2
            g = f[k] * diff
            grad_w = g[:, None] * C[j]
            grad_c = g[:, None] * W[i]
            np.subtract.at(W, i, LEARNING_RATE * grad_w / np.sqrt(gW[i]))
            np.subtract.at(C, j, LEARNING_RATE * grad_c / np.sqrt(gC[j]))
            np.subtract.at(bw, i, LEARNING_RATE * g / np.sqrt(gbw[i]))
            np.subtract.at(bc, j, LEARNING_RATE * g / np.sqrt(gbc[j]))
            np.add.at(gW, i, grad_w ** 2)
            np.add.at(gC, j, grad_c ** 2)
            np.add.at(gbw, i, g ** 2)
            np.add.at(gbc, j, g ** 2)
        print(f"  epoch {epoch + 1}/{EPOCHS}  mean loss {total_loss / len(X):.4f}")

    return words, W + C  #final vector = word vector + context vector


print("Training GloVe...")
start = time.time()
try:
    glove_words, glove_vectors = train_glove_library()
    print("  used glove_python_binary")
except ImportError:
    print("  glove_python_binary is not available for this Python version, using the numpy version")
    glove_words, glove_vectors = train_glove_numpy()
print(f"  GloVe trained in {time.time() - start:.0f} s")

glove = KeyedVectors(vector_size=VECTOR_SIZE)
glove.add_vectors(glove_words, np.asarray(glove_vectors, dtype=np.float32))

#Task 1.3: Save the GloVe embeddings to disk
glove.save_word2vec_format(str(MODELS_DIR / "glove_vectors.txt"), binary=False)
print("GloVe saved to models/glove_vectors.txt")


#Part 2: Experiments
models = {"Word2Vec": w2v.wv, "FastText": fasttext.wv, "GloVe": glove}


def has_vector(kv, word):
    #FastText can build a vector for any word from its n-grams; Word2Vec and GloVe cannot
    try:
        kv[word]
        return True
    except KeyError:
        return False


print("\n========== Experiment 1: OOV words ==========")
for word in ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]:
    result = ", ".join(f"{name}: {'yes' if has_vector(kv, word) else 'no'}" for name, kv in models.items())
    print(f"  {word:<15} vector? -> {result}")

print("\n========== Experiment 2: Rare words (similarity) ==========")
for a, b in [("unteachable", "teacher"), ("recomputation", "computation"), ("unnaturalness", "natural")]:
    print(f"  ({a}, {b})")
    for name, kv in models.items():
        if has_vector(kv, a) and has_vector(kv, b):
            print(f"    {name:<9} {kv.similarity(a, b):.4f}")
        else:
            print(f"    {name:<9} no vector")

print("\n========== Experiment 3: Top 5 most similar words ==========")
for word in ["teaching", "computation"]:
    print(f"  {word}:")
    for name, kv in models.items():
        top = kv.most_similar(word, topn=5)
        print(f"    {name:<9} " + ", ".join(f"{w} ({s:.2f})" for w, s in top))

print("\n========== Experiment 4: Analogies ==========")
for a, b, c in [("teacher", "teaching", "computer"), ("natural", "naturally", "quick")]:
    #a : b = c : ?   ->   vector(b) - vector(a) + vector(c)
    print(f"  {a} : {b} = {c} : ?")
    for name, kv in models.items():
        top = kv.most_similar(positive=[b, c], negative=[a], topn=3)
        print(f"    {name:<9} " + ", ".join(f"{w} ({s:.2f})" for w, s in top))