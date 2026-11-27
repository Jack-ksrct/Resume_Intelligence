"""Tokenizer helpers using the selected model tokenizer."""
def tokenize(text, tokenizer):
    return tokenizer(text, add_special_tokens=False)["input_ids"]

def word_frequencies(text, tokenizer=None, top_n=30):
    from collections import Counter
    words = tokenizer.tokenize(text) if tokenizer else text.split()
    return Counter(words).most_common(top_n)
