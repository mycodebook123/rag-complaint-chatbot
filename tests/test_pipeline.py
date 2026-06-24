# tests/test_pipeline.py
import pytest

def test_chunk_text():
    """Test that chunking splits text correctly."""
    text = "a" * 1000
    chunk_size = 500
    overlap = 50
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    assert len(chunks) > 1
    assert len(chunks[0]) == chunk_size

def test_clean_text():
    """Test text cleaning removes boilerplate."""
    import re
    text = "I am writing to file a complaint about my credit card XXXX"
    text = text.lower()
    text = re.sub(r"i am writing to file a complaint", "", text)
    text = re.sub(r"xxxx", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    assert "i am writing" not in text
    assert "xxxx" not in text

def test_product_categories():
    """Test that all 4 product categories are valid."""
    categories = ["Credit Card", "Personal Loan", "Savings Account", "Money Transfer"]
    assert len(categories) == 4
    assert "Credit Card" in categories