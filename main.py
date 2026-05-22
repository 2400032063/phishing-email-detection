import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Email dataset
data = {
    'email': [
        'Congratulations! You won a free iPhone',
        'Meeting tomorrow at 10 AM',
        'Click here to claim your reward',
        'Project report attached',
        'Urgent! Your bank account is hacked',
        'Lunch at 1 PM',
        'Win money now',
        'Please review document'
    ],

    'label': [
        'Phishing',
        'Safe',
        'Phishing',
        'Safe',
        'Phishing',
        'Safe',
        'Phishing',
        'Safe'
    ]
}

# Convert data into table
df = pd.DataFrame(data)

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['email'])

# Labels
y = df['label']

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

# Predict results
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test new email
test_email = ["Claim your free prize now"]

test_data = vectorizer.transform(test_email)

prediction = model.predict(test_data)

print("\nPrediction:")
print(prediction[0])