def corpus_bleu(predictions,references):
    from sacrebleu.metrics import BLEU
    return BLEU().corpus_score(predictions,[references]).score if predictions else None
