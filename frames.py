"""KTH action clips, official person split and centered windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import re
import zipfile

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
ROOT = Path('data')
BASE = 'https://www.csc.kth.se/cvap/actions/'
ACTIONS = ['walking','jogging','running','boxing','handclapping','handwaving']
NAMES = ['Walking','Jogging','Running','Boxing','Hand clapping','Hand waving']
PEOPLE = {'train': [11,12,13,14,15,16,17,18],
          'validation': [19,20,21,23,24,25,1,4],
          'test': [22,2,3,5,6,7,8,9,10]}
HEIGHT, WIDTH = 48, 64
PAST, FUTURE = 5, 5

def download(root=ROOT):
    root.mkdir(exist_ok=True)
    def get(filename):
        target = root / filename
        if target.is_file() and (filename.endswith('.txt') or zipfile.is_zipfile(target)):
            return
        tmp = root / (filename+'.part')
        urlretrieve(BASE+filename,tmp)
        if filename.endswith('.zip') and not zipfile.is_zipfile(tmp):
            raise ValueError(f'Invalid archive {filename}')
        tmp.replace(target)
        print('Downloaded',filename,flush=True)
    names = ['00sequences.txt']+[k+'.zip' for k in ACTIONS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get,names))

def annotations(path):
    lookup = {}
    for line in Path(path).read_text(encoding='latin1').splitlines():
        if not line.startswith('person') or '*missing*' in line:
            continue
        key = line.split()[0]
        intervals = [(int(a),int(b)) for a,b in re.findall(r'(\d+)-(\d+)',line)]
        assert intervals and all(0 < a <= b for a,b in intervals)
        lookup[key] = intervals
    assert len(lookup)==599 and sum(map(len,lookup.values()))==2391
    return lookup

def decode(video, limit=None):
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        while limit is None or len(frames)<limit:
            ok,frame = cap.read()
            if not ok:
                break
            frames.append(gray(frame))
    finally:
        cap.release()
    if len(frames)<3:
        raise ValueError(f'Too few decodable frames in {video}')
    return np.stack(frames)

def gray(frame):
    small=cv2.resize(frame,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)

def windows(key,frames,intervals):
    """Each label supplies one center window. Frame numbers are one-based."""
    person,action,scene=key.split('_')
    person=int(person[6:])
    split=next(k for k,v in PEOPLE.items() if person in v)
    length=PAST+FUTURE
    for i,(start,end) in enumerate(intervals,1):
        stop=min(len(frames),end)
        assert stop-start+1>=length
        offset=start-1+(stop-start+1-length)//2
        yield frames[offset:offset+length],dict(
            id=f'{key}_{i}',split=split,person=person,action=action,scene=scene,
            start=offset+1,last_input=offset+PAST,last_target=offset+length,
            annotated_end=end,available_end=stop)

def dataset(root=ROOT):
    cache=root/'kth_5plus5_48x64.npz'
    if not cache.exists():
        download(root)
        labels=annotations(root/'00sequences.txt')
        found={}
        for action in ACTIONS:
            print('Decoding',action,flush=True)
            with zipfile.ZipFile(root/(action+'.zip')) as archive, TemporaryDirectory() as tmp:
                for name in sorted(archive.namelist()):
                    key=Path(name).stem.split('_uncomp')[0]
                    if key not in labels or not name.lower().endswith('.avi'):
                        continue
                    path=Path(tmp)/'video.avi'
                    path.write_bytes(archive.read(name))
                    found[key]=list(windows(key,decode(path),labels[key]))
        assert set(found)==set(labels)
        clips,rows=zip(*(row for k in sorted(found) for row in found[k]))
        np.savez_compressed(cache,clips=np.stack(clips),rows=pd.DataFrame(rows).to_json(orient='records'))
    import json
    with np.load(cache,allow_pickle=False) as saved:
        clips=saved['clips']
        meta=pd.DataFrame(json.loads(str(saved['rows'])))
    assert clips.shape==(2391,PAST+FUTURE,HEIGHT,WIDTH)
    assert meta.id.is_unique and meta.groupby('person').split.nunique().max()==1
    assert (meta.last_target<=meta.available_end).all()
    return clips,meta

if __name__=='__main__':
    clips,meta=dataset()
    print(clips.shape,meta.split.value_counts())
