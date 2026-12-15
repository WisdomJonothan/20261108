"""Load the local, integer-indexed assessment replay. No original document identifiers needed."""
import json
from pathlib import Path

def prepare(ds,name=None):
    data=[]
    source=Path(__file__).with_name(ds+'_numeric.json')
    for q,((n,m),grades,ranks) in enumerate(json.loads(source.read_text())):
        rel={i:g for i,g in enumerate(grades) if g is not None}
        rel.update({-(j+1):1 if j<n else 2 for j in range(n+m)})
        data.append((q,rel,ranks))
    return data

