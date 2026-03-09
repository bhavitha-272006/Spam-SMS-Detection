import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Machine Learning Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

# ===============================
# 1. Load Dataset
# ===============================

print("\nLoading Dataset...")

data = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

print("\nDataset Preview:")
print(data.head())

# ===============================
# 2. Data Preprocessing
# ===============================

data['label'] = data['label'].map({'ham': 0, 'spam': 1})

data.dropna(inplace=True)

print("\nDataset Shape:", data.shape)

# ===============================
# 3. Spam vs Ham Visualization
# ===============================

plt.figure(figsize=(6,4))

sns.countplot(x='label', data=data)

plt.title("Spam vs Ham Distribution")

plt.xlabel("Label (0 = Ham, 1 = Spam)")

plt.ylabel("Count")

plt.show()

# ===============================
# 4. WordCloud Visualization
# ===============================

print("\nGenerating WordCloud...")

spam_words = " ".join(data[data['label'] == 1]['message'])

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(spam_words)

plt.figure(figsize=(10,5))

plt.imshow(wordcloud, interpolation='bilinear')

plt.axis("off")

plt.title("Most Common Words in Spam Messages")

plt.show()

# ===============================
# 5. Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# ===============================
# 6. TF-IDF Vectorization
# ===============================

vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

# ===============================
# 7. Train Multiple Models
# ===============================

models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(),

    "SVM": LinearSVC()

}

results = {}

for name, model in models.items():

    print("\n==============================")

    print("Training Model:", name)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, predictions)

    results[name] = acc

    print("Accuracy:", acc)

    print("\nClassification Report:\n")

    print(classification_report(y_test, predictions))

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(4,3))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    plt.title(f"Confusion Matrix - {name}")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.show()

# ===============================
# 8. Find Best Model
# ===============================

best_model_name = max(results, key=results.get)

print("\nBest Model:", best_model_name)

best_model = models[best_model_name]

# ===============================
# 9. Train Best Model Again
# ===============================

best_model.fit(X_train_tfidf, y_train)

# ===============================
# 10. Save Model
# ===============================

pickle.dump(best_model, open("spam_model.pkl", "wb"))

pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel saved successfully!")

# ===============================
# 11. Test Custom Messages
# ===============================

while True:

    message = input("\nEnter message (type exit to stop): ")

    if message.lower() == "exit":
        break

    message_vector = vectorizer.transform([message])

    prediction = best_model.predict(message_vector)

    if prediction[0] == 1:

        print("Spam Message 🚨")

    else:

        print("Not Spam Message ✅")