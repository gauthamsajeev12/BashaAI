from bhasha_ai.core import chunk_text

def test_chunk_text_returns_content():
    chunks = chunk_text("First sentence. " * 100, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)

def test_empty_text():
    assert chunk_text("   ") == []
