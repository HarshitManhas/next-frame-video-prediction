"""Forecast the five frames after a chosen point in a local video."""
from frames import gray,PAST,FUTURE
from forecast import load_model,rollout,OUT,METHODS

# %% predict
import json
from pathlib import Path
import numpy as np
import cv2

def read_past(path,seconds=0):
    """Sample 0, 40, 80, 120 and 160 ms after the start time. Never read targets."""
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps<20:
            raise ValueError('Provide a readable video at 20 fps or faster, ideally 25 fps.')
        if not np.isfinite(seconds) or seconds<0:
            raise ValueError('Start time must be nonnegative.')
        indices=np.rint((seconds+np.arange(PAST)/25)*fps).astype(int)
        if len(set(indices))!=PAST:
            raise ValueError('This start time and frame rate would duplicate frames. Try 25 fps or faster.')
        if indices[0] and not cap.set(cv2.CAP_PROP_POS_FRAMES,int(indices[0])):
            raise ValueError('This video cannot seek to the selected start.')
        observed=[]
        for i in range(indices[0],indices[-1]+1):
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Not enough frames at this start time.')
            if i in indices:
                observed.append(gray(frame))
        return np.stack(observed)
    finally:
        cap.release()

def predict_video(path,start=0,method=None,root=OUT):
    if method is None:
        method=json.loads((Path(root)/'config.json').read_text())['selected']
    context=read_past(path,start)
    forecast=rollout(context[None],load_model(method,root))[0]
    return context,forecast,method

def save_prediction(context,forecast,method,path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,5,figsize=(11,4),layout='constrained')
    for row,(frames,name) in enumerate([(context,'Observed'),(forecast,method)]):
        for j,frame in enumerate(frames):
            ax=axes[row,j]
            ax.imshow(frame,cmap='gray',vmin=0,vmax=255)
            ax.set_title(f'{name} {(j+1 if row else j-4)*40:+d} ms',fontsize=10)
            ax.axis('off')
    fig.savefig(path,dpi=150,bbox_inches='tight')
    return fig

# %% command
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--start',type=float,default=0,help='Start of the five observed frames, in seconds')
    parser.add_argument('--model',choices=METHODS)
    parser.add_argument('--out',type=Path,default=Path('predicted.png'))
    args=parser.parse_args()
    data=predict_video(args.video,args.start,args.model,Path(__file__).resolve().parent/'results')
    save_prediction(*data,args.out)
    print('Saved',args.out,'using',data[-1])
