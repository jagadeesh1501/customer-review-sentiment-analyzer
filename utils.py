import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (only runs once, then cached)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Same cleaning logic used in Step 7 of the training notebook.
    Must stay identical to how the model was trained, otherwise
    predictions will be inconsistent with training-time preprocessing.
    """
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)                      # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)            # URLs
    text = re.sub(r"[^\x00-\x7F]+", " ", text)               # emojis / non-ascii
    text = re.sub(r"\d+", " ", text)                          # numbers
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)  # punctuation
    text = re.sub(r"\s+", " ", text).strip()                  # extra whitespace
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]        # stopword removal
    tokens = [lemmatizer.lemmatize(t) for t in tokens]        # lemmatization
    return " ".join(tokens)
