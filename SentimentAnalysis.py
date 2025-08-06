import pandas as pd
from sklearn.utils import resample 
import re 
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize

pd.set_option('display.max_columns', None)         # Show all columns
pd.set_option('display.width', 1000)               # Set wider console width
pd.set_option('display.max_colwidth', None) 

# Load the uploaded dataset
file_path = "C:\\Users\\yapji\\Downloads\\EMOTION_DATASET.csv"
df = pd.read_csv(file_path)

# Display basic info and the first few rows
df_info = df.info()
df_head = df.head()
df_columns = df.columns
df_label_counts = df[df.columns[-1]].value_counts()

df_info, df_head, df_columns, df_label_counts


# Target per class to reach approx. 2000 total
target_per_class = 350
# Group the dataset by label
balanced_samples = []

for label in sorted(df['label'].unique()):
    class_subset = df[df['label'] == label]
    sample_count = min(target_per_class, len(class_subset))
    sampled = resample(class_subset, n_samples=sample_count, random_state=42)
    balanced_samples.append(sampled)

# Combine the balanced samples
df_balanced = pd.concat(balanced_samples).sample(frac=1, random_state=42).reset_index(drop=True)

# Check new class distribution
df_balanced_distribution = df_balanced['label'].value_counts()



print("Balanced dataset shape:", df_balanced.shape)
print("\nLabel distribution:")
print(df_balanced['label'].value_counts())


import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stop_words = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove URLs, mentions, hashtags, digits, and special characters
    text = re.sub(r"http\S+|www\S+|@\w+|#\w+|\d+|[^a-z\s]", "", text)
    # Tokenize
    tokens = text.split()
    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words]
    # Join back into cleaned string
    return " ".join(tokens)

# Apply the cleaning function
df_balanced['cleaned_text'] = df_balanced['text'].apply(clean_text)

# View a few cleaned results
print(df_balanced[['text', 'cleaned_text', 'label']].head(5))

print("\n\n")

import nltk
from nltk.stem import WordNetLemmatizer



lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    return ' '.join([lemmatizer.lemmatize(word) for word in text.split()])

df_balanced['lemmatized_text'] = df_balanced['cleaned_text'].apply(lemmatize_text)

print(df_balanced[['cleaned_text', 'lemmatized_text']].head())



lemmatizer = WordNetLemmatizer()

# Function to convert POS tag to lemmatizer format
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Lemmatization function with POS tagging
def lemmatize_text(text):
    tokens = word_tokenize(text)
    pos_tags = pos_tag(tokens)
    lemmatized_words = [
        lemmatizer.lemmatize(word, get_wordnet_pos(pos))
        for word, pos in pos_tags
    ]
    return ' '.join(lemmatized_words)

# Apply to your DataFrame
df_balanced['lemmatized_text'] = df_balanced['cleaned_text'].apply(lemmatize_text)


X = df_balanced['lemmatized_text']
y = df_balanced['label']

# Train/test splita
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = MultinomialNB(alpha=0.5)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
    

