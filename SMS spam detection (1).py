#!/usr/bin/env python
# coding: utf-8

# ---
# ## Step 1 – Understand the Problem
# |Question|Answer|
# |---|---|
# |Target (What we predict)|Whether an SMS message is Spam or Ham (Not Spam)|
# |Task|**Classification** – Binary classification (2 categories)|
# |Features (Clues)|The words, phrases, and patterns present in the SMS message|
# |Measure|Precision, Recall, and F1-score (focus on spam precision to reduce false spam alerts)|
# |User|Individuals or organizations who want to automatically identify unwanted, fraudulent, or suspicious SMS messages|

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\p19.csv",encoding="latin1")
print(df.shape)
df.head()


# ---
# ## Step2-explore the data

# In[4]:


df.info()
print("\nMissing values:\n",df.isnull().sum())
print("Duplicate rows:",df.duplicated().sum())


# In[5]:


df = df.iloc[:, :2]
df.columns = ["label", "message"]

print(df["label"].value_counts())

df["label"].value_counts().plot(kind="bar", color=["skyblue", "salmon"])

plt.title("Spam vs Ham Messages")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()


# In[6]:


spam_names = {
    "ham": "Not Spam",
    "spam": "Spam"
}

df["label"] = df["label"].map(spam_names)

print(df["label"].value_counts())


# In[7]:


from sklearn.feature_extraction.text import CountVectorizer

for category in df["label"].unique():
    cv = CountVectorizer(stop_words="english", max_features=8)

    cv.fit(df.loc[df["label"] == category, "message"])

    print(f"{category:9s}: {','.join(cv.get_feature_names_out())}")


# ---
# ## Step 4 - Clean the data
# 

# In[8]:


df = df.drop_duplicates(subset="message").copy()
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
df["clean_text"] = df["message"].apply(clean_text)
df[["message", "clean_text", "label"]].head()


# ## step5-train test data

# In[12]:


from sklearn.model_selection import train_test_split

df_train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)
x_train, y_train = df["clean_text"], df["label"]
x_test, y_test = test["clean_text"], test["label"]

print("Training sentences:", len(x_train))
print("Testing sentences:", len(x_test))


# ## Step 6: Turn text into numbers

# In[14]:


from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

x_train_vec = tfidf.fit_transform(x_train)

x_test_vec = tfidf.transform(x_test)

print("Each sentence is now a row of",
      x_train_vec.shape[1], "numbers")


# ## Step 7 – Train models

# In[15]:


from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=10000),
    "Linear SVC": LinearSVC(dual="auto")
}

results = []

for name, model in models.items():

    model.fit(x_train_vec, y_train)

    pred = model.predict(x_test_vec)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1": f1_score(y_test, pred, average="macro", zero_division=0)
    })

results = pd.DataFrame(results).round(3).sort_values(
    "F1", ascending=False
)

print(results)


# ## Step 8: Evaluate and compare

# In[17]:


from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

best_name = results.iloc[0]["Model"]

best_model = models[best_name]

pred = best_model.predict(x_test_vec)

print("Best model:", best_name)

print(classification_report(y_test, pred))

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred,
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title(f"Confusion Matrix - {best_name}")
plt.show()


# In[18]:


train_pred = best_model.predict(x_train_vec)
print("Train F1:", round(f1_score(y_train, train_pred, average="macro"), 3))
print("Test F1:", round(f1_score(y_test, pred, average="macro"), 3))


# ## Step 9 – Test new sentences (Spam Detector)

# In[23]:


new = [
    "I am happy, I passed my exam!",
    "I feel really lonely tonight",
    "Why does nobody listen to me, this is so irritating",
    "I am scared about tomorrow's interview"
]
new_predictions = best_model.predict(
    tfidf.transform([clean_text(s) for s in new])
)
for sentence, p in zip(new, new_predictions):
    print(f"{p:9s} <- {sentence}")


# In[25]:


import joblib
joblib.dump(best_model, "spam_model.pkl")
joblib.dump(tfidf, "tfidf.pkl")
print("Saved spam_model.pkl and tfidf.pkl successfully!")


# In[ ]:





# In[ ]:




