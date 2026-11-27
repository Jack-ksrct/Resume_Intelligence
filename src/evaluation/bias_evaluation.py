"""Category-stratified error only when an explicit non-sensitive category exists."""
from .extraction_metrics import field_scores
def category_metrics(rows, predictions, references, category_key="category", min_group_size=5):
    groups={}
    for row,p,r in zip(rows,predictions,references):
        category=row.get(category_key)
        if category is None: continue
        groups.setdefault(str(category),[[],[]]); groups[str(category)][0].append(p); groups[str(category)][1].append(r)
    eligible={k:v for k,v in groups.items() if len(v[0])>=min_group_size}
    if not eligible:
        return {"status":"not_evaluated","reason":f"No category has at least {min_group_size} held-out samples; group-level results would be too unstable."}
    return {k:field_scores(*v) for k,v in eligible.items()}
