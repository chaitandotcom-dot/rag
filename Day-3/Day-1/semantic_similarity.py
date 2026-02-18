import math
from typing import List

class SemanticSimilarity:
    """
    A similarity calculator that measures how "close" two vectors are.
    """

    def __init__(self):
        """Initialize our similarity calculator"""
        print("Semantic Similarity Calculator ready")

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        """

        # Ensure vectors are the same length
        if len(vec1) != len(vec2):
            raise ValueError(f"Vectors must be same length! Got {len(vec1)} and {len(vec2)}")

        # Step 1 - Dot product (A · B)
        dot_product = sum(a * b for a, b in zip(vec1, vec2))

        # Step 2 - Magnitude of vec1 (||A||)
        magnitude1 = math.sqrt(sum(a * a for a in vec1))

        # Step 3 - Magnitude of vec2 (||B||)
        magnitude2 = math.sqrt(sum(b * b for b in vec2))

        # Handle zero vector case
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        # Step 4 - Cosine similarity formula
        similarity = dot_product / (magnitude1 * magnitude2)

        return similarity

    def interpret_similarity(self, score: float) -> str:
        """
        Convert similarity score to human-readable interpretation.
        """

        if score >= 0.9:
            return "Nearly identical!"
        elif score >= 0.7:
            return "Very similar"
        elif score >= 0.5:
            return "Somewhat similar"
        elif score >= 0.3:
            return "A bit related"
        else:
            return "Quite different"

    def compare_multiple(self, base_vec: List[float], compare_vecs: dict) -> dict:
        """
        Compare one vector against multiple others.
        """

        results = {}

        # Calculate similarity for each comparison
        for name, vec in compare_vecs.items():
            similarity = self.cosine_similarity(base_vec, vec)
            results[name] = similarity

        # Sort by similarity (highest first)
        sorted_results = dict(
            sorted(results.items(), key=lambda x: x[1], reverse=True)
        )

        return sorted_results
