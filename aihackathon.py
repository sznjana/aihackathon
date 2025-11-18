import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

df = pd.read_csv("resume_dataset.csv")

TEXT_COLUMN = "Resume"

stop_words = {
    "the","is","in","and","to","of","a","an","for","on","with","as","at","by",
    "this","that","it","from","are","was","be","or","have","has","had","but",
    "can","will","shall","may","would","could","should","you","your","our"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    cleaned_words = []
    for w in words:
        if w not in stop_words:
            cleaned_words.append(w)
    return " ".join(cleaned_words)

cleaned_list = []
for item in df[TEXT_COLUMN]:
    cleaned_list.append(clean_text(item))

df["clean_text"] = cleaned_list

train_x, test_x = train_test_split(df["clean_text"], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=3000)
X_train = vectorizer.fit_transform(train_x)
X_test = vectorizer.transform(test_x)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(X_train)

def top_keywords(model, vec, n=15):
    words = vec.get_feature_names_out()
    cluster_dict = {}
    for i in range(len(model.cluster_centers_)):
        center = model.cluster_centers_[i]
        sorted_index = center.argsort()[-n:]
        top_words = []
        for j in range(len(sorted_index)-1, -1, -1):
            top_words.append(words[sorted_index[j]])
        cluster_dict[i] = top_words
    return cluster_dict

keywords = top_keywords(kmeans, vectorizer)

for c in keywords:
    print("\nCluster", c, ":", keywords[c])

cluster_names = {
    0: "Data Scientist",
    1: "Software Engineer",
    2: "Web Developer",
    3: "Business Analyst",
    4: "HR"
}

cluster_ids = kmeans.predict(vectorizer.transform(df["clean_text"]))
role_list = []
for cid in cluster_ids:
    role_list.append(cluster_names[cid])

df["cluster_id"] = cluster_ids
df["predicted_role"] = role_list

pca = PCA(n_components=2)
points = pca.fit_transform(vectorizer.transform(df["clean_text"]).toarray())
df["pca_x"] = points[:, 0]
df["pca_y"] = points[:, 1]

df.to_csv("clustered_resumes_output.csv", index=False)
print("\nGenerated: clustered_resumes_output.csv")