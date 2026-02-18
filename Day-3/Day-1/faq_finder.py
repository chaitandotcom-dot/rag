#!/usr/bin/env python3
"""
intelligent_faq_finder.py

Standalone version of your Intelligent FAQ Finder demo.
Includes minimal TextCleaner and SemanticSimilarity utilities so the file runs out-of-the-box.
"""

import re
from typing import List, Dict

# ---------------------------
# Lightweight TextCleaner
# ---------------------------
class TextCleaner:
    """
    Minimal text cleaning utility.
    - lowercases text
    - removes punctuation
    - collapses whitespace
    - optionally can strip non-ASCII (kept simple here)
    """
    def __init__(self, remove_non_ascii: bool = False):
        self.remove_non_ascii = remove_non_ascii
        # keep a compiled regex for speed
        self._punct_re = re.compile(r"[^\w\s]", flags=re.UNICODE)
        self._multi_space_re = re.compile(r"\s+")

    def clean_text(self, text: str) -> str:
        if text is None:
            return ""
        # lower
        t = text.lower()
        # optionally strip non-ascii
        if self.remove_non_ascii:
            t = t.encode("ascii", errors="ignore").decode("ascii")
        # remove punctuation (keeps underscores and word characters)
        t = self._punct_re.sub(" ", t)
        # collapse whitespace
        t = self._multi_space_re.sub(" ", t).strip()
        return t

# ---------------------------
# Minimal SemanticSimilarity (not required by current logic,
# but useful to have if you want to extend)
# ---------------------------
class SemanticSimilarity:
    """
    Small helper class. Currently contains a jaccard helper for sets/strings.
    Placeholder for more advanced methods (embeddings / cosine) if needed later.
    """
    @staticmethod
    def jaccard_from_sets(a: set, b: set) -> float:
        if not a and not b:
            return 1.0
        union = a.union(b)
        if not union:
            return 0.0
        return len(a.intersection(b)) / len(union)

# ---------------------------
# FAQFinder (your main class)
# ---------------------------
class FAQFinder:
    """
    An intelligent FAQ matching system! 🤖

    See the user's original docstring for behavior.
    """
    def __init__(self):
        # Initialize TextCleaner
        self.cleaner = TextCleaner()

        # Initialize SemanticSimilarity
        self.similarity = SemanticSimilarity()

        # Initialize empty list for FAQs
        self.faqs = []

        # Words to ignore (they don't help us match questions)
        self.stop_words = {
            'a', 'an', 'the', 'is', 'are', 'am', 'be', 'to', 'of', 'in',
            'on', 'at', 'for', 'with', 'do', 'does', 'i', 'you', 'we',
            'they', 'there', 'can', 'will', 'it', 'what', 'how', 'when', 'where'
        }

        # Words that mean the same thing (helps with matching!)
        self.synonyms = {
            'sign': ['register', 'signup', 'join', 'enroll'],
            'register': ['sign', 'signup', 'join', 'enroll'],
            'signup': ['sign', 'register', 'join', 'enroll'],
            'pay': ['fee', 'cost', 'price', 'money', 'charge'],
            'fee': ['pay', 'cost', 'price', 'money', 'charge'],
            'cost': ['pay', 'fee', 'price', 'money', 'charge'],
            'start': ['schedule', 'time', 'begin', 'when'],
            'time': ['schedule', 'start', 'when'],
            'when': ['time', 'schedule', 'start'],
            'where': ['venue', 'location', 'place'],
            'venue': ['where', 'location', 'place'],
            'location': ['where', 'venue', 'place']
        }

        print("[OK] FAQ Finder initialized with smart matching!")

    def add_faq(self, question: str, answer: str):
        """
        Add a question-answer pair to our knowledge base.
        """
        self.faqs.append({
            'question': question,
            'answer': answer,
            'question_clean': self.cleaner.clean_text(question)
        })

    def load_from_file(self, filepath: str):
        """
        Load FAQs from a file with format: Question|Answer per line.
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as file:
                for line in file:
                    line = line.strip()
                    if line and '|' in line:
                        question, answer = line.split('|', 1)
                        self.add_faq(question.strip(), answer.strip())

            print(f"✅ Loaded {len(self.faqs)} FAQs from {filepath}")
        except FileNotFoundError:
            print(f"❌ File not found: {filepath}")
        except Exception as e:
            print(f"❌ Error loading file: {e}")

    def expand_with_synonyms(self, words: set) -> set:
        """
        Expand a set of words with their synonyms.
        """
        expanded = set(words)
        for word in words:
            if word in self.synonyms:
                expanded.update(self.synonyms[word])
        return expanded

    def find_answer(self, user_question: str, threshold: float = 0.15) -> Dict:
        """
        Find the best matching answer for a user's question.
        """
        if not self.faqs:
            return {
                'answer': "❌ No FAQs loaded yet! Please add some FAQs first.",
                'confidence': 0.0,
                'matched_question': None
            }

        # Step 1 & 2 - Clean and tokenize user question
        user_clean = self.cleaner.clean_text(user_question)

        # Split into words and remove stop words
        user_words_raw = set(user_clean.split()) - self.stop_words

        # Step 3 - Expand with synonyms
        user_words = self.expand_with_synonyms(user_words_raw)

        # Handle case where all words were stop words
        if not user_words:
            user_words = set(user_clean.split())

        # Step 4: Find best matching FAQ
        best_match = None
        best_score = 0.0

        for faq in self.faqs:
            # Process FAQ question same way as user question
            faq_words_raw = set(faq['question_clean'].split()) - self.stop_words
            faq_words = self.expand_with_synonyms(faq_words_raw)

            if not faq_words:
                faq_words = set(faq['question_clean'].split())

            # Calculate Jaccard similarity (overlap / union)
            intersection = user_words.intersection(faq_words)
            union = user_words.union(faq_words)

            if len(union) > 0:
                score = len(intersection) / len(union)
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_match = faq

        # Step 5: Return result (if confident enough)
        if best_score < threshold:
            return {
                'answer': "I couldn't find a good answer to that question. Could you rephrase it?",
                'confidence': best_score,
                'matched_question': None
            }

        return {
            'answer': best_match['answer'],
            'confidence': best_score,
            'matched_question': best_match['question']
        }

# ============================================================================
# DEMO (unchanged, just integrated)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("INTELLIGENT FAQ FINDER DEMO - Your First AI Application!")
    print("=" * 70 + "\n")

    # Create our finder
    finder = FAQFinder()

    # Sample GDG event FAQs
    print("[DATA] Loading GDG Event FAQs...\n")

    gdg_faqs = [
        {
            'question': "How do I register for the event?",
            'answer': "Visit our website at gdg.community.dev and click the 'Register' button on the event page."
        },
        {
            'question': "What is the event schedule?",
            'answer': "The workshop runs from 2:00 PM to 5:00 PM with lunch break in between."
        },
        {
            'question': "Where is the venue located?",
            'answer': "The event is at Tech Hub Innovation Center, 123 Innovation Street, Downtown."
        },
        {
            'question': "Is there a registration fee?",
            'answer': "No, all GDG events are completely free to attend!"
        },
        {
            'question': "What should I bring to the workshop?",
            'answer': "Bring your laptop with Python 3.8+ installed, a charger, and enthusiasm to learn!"
        },
        {
            'question': "Can beginners attend?",
            'answer': "Absolutely! Our workshops are designed for all skill levels, from beginners to advanced."
        },
        {
            'question': "Will there be food?",
            'answer': "Yes! We provide coffee, snacks throughout the day, and lunch."
        },
        {
            'question': "What technologies will be covered?",
            'answer': "We'll cover Python, AI fundamentals, vector databases, RAG systems, and LLM integration."
        }
    ]

    for faq in gdg_faqs:
        finder.add_faq(faq['question'], faq['answer'])

    print(f"[OK] Loaded {len(gdg_faqs)} FAQs into the system\n")

    print("-" * 70)
    print("[TEST] Let's try different ways of asking the same questions!")
    print("-" * 70 + "\n")

    # Test queries - notice how they use different wording!
    test_queries = [
        ("How can I sign up?", "Original: 'How do I register?'"),
        ("What time does it start?", "Original: 'What is the event schedule?'"),
        ("Do I need to pay anything?", "Original: 'Is there a registration fee?'"),
        ("Where is it happening?", "Original: 'Where is the venue?'"),
        ("What do I need to bring?", "Original: 'What should I bring?'"),
    ]

    for query, hint in test_queries:
        result = finder.find_answer(query)
        matched = result['matched_question'] or "None"
        print(f"User asks: \"{query}\"")
        print(f"  Matched: {matched}")
        print(f"  Confidence: {result['confidence']:.0%} {'[✓]' if result['confidence'] > 0.5 else '[OK]'}")
        print(f"  Answer: {result['answer']}")
        print(f"  Hint: {hint}")
        print()

    print("-" * 70)
    print("[TEST] What happens with unrelated questions?")
    print("-" * 70 + "\n")

    unrelated = [
        "What's the weather like?",
        "Who won the game yesterday?",
    ]

    for query in unrelated:
        result = finder.find_answer(query)
        print(f"User asks: \"{query}\"")
        print(f"  Confidence: {result['confidence']:.0%}")
        print(f"  Answer: {result['answer']}")
        print()
