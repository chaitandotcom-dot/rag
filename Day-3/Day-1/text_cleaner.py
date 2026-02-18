import re
import string

class TextCleaner:
    """
    A friendly text cleaning assistant!
    """
    
    def __init__(self):
        """
        Initialize our cleaner with Python's built-in punctuation list.
        """
        # Store punctuation characters
        self.punctuation = string.punctuation
        
        print("TextCleaner ready!")
    
    def clean_text(self, text):
        """
        Clean text: lowercase, strip whitespace, remove special characters
        """
        # Step 1 - Convert to lowercase
        text = text.lower()
        
        # Step 2 - Remove leading/trailing whitespace
        text = text.strip()
        
        # Step 3 - Keep only letters, numbers, and spaces
        text = re.sub(r'[^a-z0-9\s]', '', text)
        
        # Step 4 - Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        return text
    
    def tokenize(self, text):
        """
        Split text into individual words (tokens).
        """
        # First clean the text
        cleaned = self.clean_text(text)
        
        # Split into words
        tokens = cleaned.split()
        
        return tokens
    
    def get_word_count(self, text):
        """
        Count how many words are in the text.
        """
        tokens = self.tokenize(text)
        return len(tokens)
