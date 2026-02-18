from typing import List, Dict
import re


class TextChunker:
    """
    Intelligent text chunking system with:
    - Word-based sliding window chunking
    - Sentence-based semantic chunking (recommended for RAG)
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        # Store configuration
        self.chunk_size = chunk_size
        self.overlap = overlap

        print("✨ TextChunker initialized!")
        print(f"   Chunk size: {chunk_size} words")
        print(f"   Overlap: {overlap} words")
        print("   Strategy: Preserve context with intelligent overlap")

    # ------------------------------------------------------------------
    # Sentence Splitting
    # ------------------------------------------------------------------

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using regex.
        """
        sentences = re.split(r'(?<=[.!?])\s+', text)
        clean_sentences = [s.strip() for s in sentences if s.strip()]
        return clean_sentences

    # ------------------------------------------------------------------
    # Word Counting
    # ------------------------------------------------------------------

    def count_words(self, text: str) -> int:
        return len(text.split())

    # ------------------------------------------------------------------
    # Word-Based Chunking (Sliding Window)
    # ------------------------------------------------------------------

    def chunk_by_words(self, text: str) -> List[Dict]:
        words = text.split()
        chunks = []

        chunk_id = 0
        start = 0
        total_words = len(words)

        while start < total_words:
            end = min(start + self.chunk_size, total_words)

            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "start_word": start,
                "end_word": end,
                "word_count": len(chunk_words),
                "method": "word-based"
            })

            chunk_id += 1

            # Move forward with overlap
            start = end - self.overlap

            # Safety check to prevent infinite loop
            if start <= chunks[-1]["start_word"]:
                break

        return chunks

    # ------------------------------------------------------------------
    # Sentence-Based Chunking (Better for RAG)
    # ------------------------------------------------------------------

    def chunk_by_sentences(self, text: str) -> List[Dict]:
        sentences = self.split_into_sentences(text)

        chunks = []
        current_chunk = []
        current_word_count = 0
        chunk_id = 0

        for sentence in sentences:
            sentence_word_count = self.count_words(sentence)

            # If adding sentence exceeds chunk_size, save current chunk
            if (current_word_count + sentence_word_count > self.chunk_size
                    and current_chunk):

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": " ".join(current_chunk),
                    "sentence_count": len(current_chunk),
                    "word_count": current_word_count,
                    "method": "sentence-based"
                })

                # Keep last 2 sentences for overlap
                overlap_sentences = (
                    current_chunk[-2:] if len(current_chunk) >= 2
                    else current_chunk
                )

                current_chunk = overlap_sentences
                current_word_count = sum(
                    self.count_words(s) for s in current_chunk
                )

                chunk_id += 1

            current_chunk.append(sentence)
            current_word_count += sentence_word_count

        # Save final chunk
        if current_chunk:
            chunks.append({
                "chunk_id": chunk_id,
                "text": " ".join(current_chunk),
                "sentence_count": len(current_chunk),
                "word_count": current_word_count,
                "method": "sentence-based"
            })

        return chunks

    # ------------------------------------------------------------------
    # Unified Interface
    # ------------------------------------------------------------------

    def chunk_text(self, text: str, method: str = "sentences") -> List[Dict]:
        if method == "words":
            return self.chunk_by_words(text)
        elif method == "sentences":
            return self.chunk_by_sentences(text)
        else:
            raise ValueError("Method must be 'words' or 'sentences'")

    # ------------------------------------------------------------------
    # Chunk Statistics
    # ------------------------------------------------------------------

    def get_chunk_stats(self, chunks: List[Dict]) -> Dict:
        if not chunks:
            return {"error": "No chunks provided"}

        word_counts = [chunk["word_count"] for chunk in chunks]

        return {
            "total_chunks": len(chunks),
            "avg_words_per_chunk": sum(word_counts) / len(word_counts),
            "min_words": min(word_counts),
            "max_words": max(word_counts),
            "total_words": sum(word_counts),
            "method": chunks[0].get("method", "unknown")
        }
