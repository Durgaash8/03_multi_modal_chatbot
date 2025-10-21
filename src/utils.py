from sentence_transformers import SentenceTransformer
import numpy as np
import json
import pickle
from sklearn.linear_model import LogisticRegression

# Load dataset
with open("data/train/train_dataset.json") as f:
    train_data = json.load(f)

texts = [item['user_input'] for item in train_data]
labels = [item['expected_output'] for item in train_data]

# Generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts).astype("float32")  # shape (n_samples, 384)

# Save embeddings
np.save("embeddings/train_embeddings_384.npy", embeddings)

# Train classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(embeddings, labels)

# Save classifier
with open("models/classifier_384.pkl", "wb") as f:
    pickle.dump(clf, f)
print("Classifier trained on 384-dim embeddings and saved")
