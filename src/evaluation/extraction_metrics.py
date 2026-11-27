import json
import re
from collections import Counter


def _normal(value):
    if value is None:
        return None
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip().casefold()
    if isinstance(value, bool):
        return value
    return value


def _field_atoms(value, prefix=""):
    """Flatten nested profile JSON into comparable path/value atoms.

    Object arrays are compared by their nested field values (rather than Python's
    string representation of an entire dictionary); scalar arrays are set-like.
    """
    atoms = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            atoms.extend(_field_atoms(child, path))
    elif isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            atoms.extend((prefix, _normal(item)) for item in value if item is not None)
        else:
            for item in value:
                atoms.extend(_field_atoms(item, prefix))
    elif value is not None:
        atoms.append((prefix, _normal(value)))
    return atoms
def json_validity_rate(outputs):
    valid=0
    for x in outputs:
        try: json.loads(x); valid+=1
        except Exception: pass
    return valid/len(outputs) if outputs else 0.0
def field_scores(predictions,references):
    tp=fp=fn=exact=field_exact=field_total=0
    for p,r in zip(predictions,references):
        try: p=json.loads(p) if isinstance(p,str) else p; r=json.loads(r) if isinstance(r,str) else r
        except Exception: fp+=1; fn+=1; continue
        exact+=p==r
        ps=Counter(_field_atoms(p)); rs=Counter(_field_atoms(r))
        field_total+=sum((ps|rs).values())
        field_exact+=sum((ps&rs).values())
        tp+=sum((ps&rs).values()); fp+=sum((ps-rs).values()); fn+=sum((rs-ps).values())
    precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    return {"precision":precision,"recall":recall,"f1":2*precision*recall/(precision+recall) if precision+recall else 0,"exact_sample_match":exact/len(references) if references else 0,"exact_field_match":field_exact/field_total if field_total else 0.0,"field_count":field_total}
