import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Define the clean_text function as in the notebook
def clean_text(text):
    text = re.sub(r'\[.*?\]', '', text)                       # remove [brackets]
    text = re.sub(r'https?://\S+|www\.\S+', '', text)         # remove URLs
    text = re.sub(r'<.*?>+', '', text)                        # remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)                   # remove special chars
    text = re.sub(r'\w*\d\w*', '', text)                      # remove alphanumeric tokens
    text = re.sub(r'\s+', ' ', text).strip()                  # normalize spaces
    text = text.lower()                                       # lowercase
    return text

# Load and prepare the data as in the original notebook
print("Loading data...")
data_fake = pd.read_csv('Fake.csv')
data_true = pd.read_csv('True.csv')

# Add class labels
data_fake["class"] = 0
data_true["class"] = 1

# Remove last 10 rows for manual testing as in the original notebook
data_fake_manual_testing = data_fake.tail(10)
data_fake = data_fake.drop(data_fake.tail(10).index)

data_true_manual_testing = data_true.tail(10)
data_true = data_true.drop(data_true.tail(10).index)

# Concatenate the data
data_merge = pd.concat([data_fake, data_true], axis=0)

# Reset index after concatenation
data_merge.reset_index(inplace=True)
data_merge.drop(['index'], axis=1, inplace=True)

# Drop unnecessary columns
data = data_merge.drop(['title','subject','date'], axis = 1)

print("Cleaning text data...")
# Clean the text using the clean_text function
data['text'] = data['text'].apply(clean_text)

# Prepare features and target
x = data['text']
y = data['class']

# Split the data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state=42)

# Vectorize the features
print("Vectorizing text data...")
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# Train the Logistic Regression model
print("Training the model...")
LR = LogisticRegression()
LR.fit(xv_train, y_train)

print("Model trained successfully!")

# Create the manual_testing function
def manual_testing(news):
    """
    Function to classify a news article as Fake or Real
    """
    # Clean the input news text using the same function used during training
    cleaned_news = clean_text(news)
    
    # Transform the cleaned text using the fitted vectorizer
    vectorized_news = vectorization.transform([cleaned_news])
    
    # Predict the class
    prediction = LR.predict(vectorized_news)
    
    # Get prediction probability 
    prob = LR.predict_proba(vectorized_news)
    
    if prediction[0] == 0:
        return "Fake News", prob[0][0]
    else:
        return "Real News", prob[0][1]

# Test with sample texts
print("\nTesting with sample news articles:")

sample_fake = "This news is completely false and made up for attention."
result, confidence = manual_testing(sample_fake)
print(f"Sample Fake: {sample_fake}")
print(f"Prediction: {result}")
print(f"Confidence: {confidence:.4f}")

sample_real = "The stock market closed higher today with strong gains across multiple sectors."
result, confidence = manual_testing(sample_real)
print(f"\nSample Real: {sample_real}")
print(f"Prediction: {result}")
print(f"Confidence: {confidence:.4f}")

# Show the original problem is fixed
print(f"\nThe original problem 'wordopt' function not defined is now fixed.")
print(f"The 'manual_testing' function is now available and working correctly.")