def matched_line(sentences):
    cleaned = [s.strip() for s in sentences if s.strip()]
    if not cleaned:
        return "Matched:"
    return "Matched: ... " + " ... ".join(cleaned) + " ..."


def format_semantic_hit(chunk_id, title, similarity, sentences):
    return f"Chunk ID: {chunk_id} | Title: {title} (Similarity: {similarity:.3f})\n" + matched_line(sentences)


def format_keyword_hit(chunk_id, title, n_sentences, sentences):
    return f"Chunk ID: {chunk_id} | Title: {title} | {n_sentences} sentences\n" + matched_line(sentences)


def format_read_chunk(chunk_id, title, text):
    return f"[Chunk ID: {chunk_id} | Title: {title}]\n{text.strip()}"


def format_error(message):
    return f"Error: {message}"


def join_hits(blocks):
    return "\n".join(blocks) if blocks else "No results found."
