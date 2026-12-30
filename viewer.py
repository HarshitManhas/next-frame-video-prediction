"""Generate the offline HTML from the 18 example windows and the benchmark."""
from pathlib import Path
import json
import base64
import numpy as np
import pandas as pd

def create():
    folder=Path('results')
    meta=pd.read_csv(folder/'examples.csv')
    scores=pd.read_csv(folder/'metrics.csv')
    config=json.loads((folder/'config.json').read_text())
    methods=scores.method.unique().tolist()
    with np.load(folder/'examples.npz',allow_pickle=False) as data:
        assert all(data[m].shape==(len(meta),5,48,64) and data[m].dtype==np.uint8
                   for m in ['past','truth']+methods)
        arrays={m:base64.b64encode(data[m].tobytes()).decode() for m in data.files}
    payload=dict(arrays=arrays,items=meta[['person','action']].to_dict('records'),
                 rows=scores.round(6).to_dict('records'),methods=methods,selected=config['selected'])
    template=Path('viewer.template.html').read_text()
    Path('Frame_explorer.html').write_text(template.replace('/*DATA*/',json.dumps(payload,separators=(',',':'))))

if __name__=='__main__':
    create()
