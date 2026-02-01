import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

base_path = os.path.dirname(__file__)
data_path = os.path.join(base_path, '..', 'data', 'spam.csv')

df = pd.read_csv(data_path, encoding='latin-1')
df = df[['v1', 'v2']] 
df.columns = ['label', 'message']

cv = CountVectorizer(stop_words='english')
X = cv.fit_transform(df['message'])
y = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\n Spam Detection Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

def predict_spam(text):
    temp = cv.transform([text]).toarray()
    res = model.predict(temp)
    return "SPAM 🚨" if res[0] == 1 else "HAM (Safe)"

print("-" * 30)
test_msg = "WINNER! You have won a 1000 cash prize. Call now to claim."
print(f"Message: {test_msg}")
print(f"Result: {predict_spam(test_msg)}")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham', 'Spam'], 
            yticklabels=['Ham', 'Spam'])

plt.title('Spam Detection - Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')

if not os.path.exists('reports'):
    os.makedirs('reports')

plt.savefig('reports/confusion_matrix.png')
print("\n✅ Graph 'reports/confusion_matrix.png' mein save ho gaya hai!")

plt.show()