"""Split document text into overlapping EmbeddingGemma token windows."""

def chunk_document(doc_id, text, tokenizer, prefix, window=512, overlap=64, max_input_tokens=2048):
    """Yield original document ID, character offsets, text and exact input length.

    Windows cover the original text; token offsets refer to tokenization without
    prompt or special tokens. Every resulting input is rechecked with the prompt.
    """
    if not 0 <= overlap < window:
        raise ValueError('Require 0 <= overlap < window')
    offsets = tokenizer(text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True, verbose=False)['offset_mapping']
    if not offsets:
        return
    start = 0
    index = 0
    while start < len(offsets):
        end = min(start + window, len(offsets))
        char_start = 0 if start == 0 else offsets[start][0]
        char_end = len(text) if end == len(offsets) else offsets[end][0]
        fragment = text[char_start:char_end]
        actual = len(tokenizer(prefix + fragment, add_special_tokens=True,
                               truncation=False, verbose=False)['input_ids'])
        if actual > max_input_tokens:
            raise ValueError(f'{doc_id} fragment {index} exceeds model limit: {actual}')
        yield {'doc_id': doc_id, 'chunk_index': index, 'char_start': char_start,
               'char_end': char_end, 'content': fragment, 'input_tokens': actual}
        if end == len(offsets):
            break
        start = end - overlap
        index += 1
