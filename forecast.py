"""Forecast KTH frames from five observations. All intensities use the 0–255 scale."""
from frames import HEIGHT, WIDTH, PAST, FUTURE, dataset

# %% setup
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

OUT=Path('results')
MODELS=['RNN','LSTM','Transformer','Mamba']
METHODS=['Repeat','Flow']+MODELS
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED=42
EPOCHS=10
BLOCK=4
PATCHES=HEIGHT*WIDTH//BLOCK**2
torch.set_num_threads(min(torch.get_num_threads(),3))
cv2.setNumThreads(1)

# %% motion
def warp(history):
    """Backward displacement at time t is reused to sample t for time t+1."""
    assert history.shape[1:]==(PAST,HEIGHT,WIDTH) and history.dtype==np.uint8
    grid=np.indices((HEIGHT,WIDTH),dtype=np.float32)[::-1].transpose(1,2,0)
    preds=[]
    for frames in history:
        flow=cv2.calcOpticalFlowFarneback(frames[-1],frames[-2],None,.5,2,9,2,5,1.1,0)
        preds.append(cv2.remap(frames[-1],grid+flow,None,cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE))
    return np.stack(preds)

def blocks(x,halo=0):
    # N,T,H,W -> N,patch,T,pixels
    size=BLOCK+2*halo
    if halo:
        x=F.pad(x,(halo,)*4,mode='replicate')
    t=x.unfold(2,size,BLOCK).unfold(3,size,BLOCK)
    return t.permute(0,2,3,1,4,5).reshape(len(x),PATCHES,x.size(1),size**2)

def combine(x):
    return x.reshape(-1,HEIGHT//BLOCK,WIDTH//BLOCK,BLOCK,BLOCK).transpose(2,3).reshape(-1,HEIGHT,WIDTH)

def features(history,base):
    # Four transitions. A 1-pixel halo gives each patch its immediate surroundings.
    x=torch.from_numpy(history).float()
    patch=blocks(x,1)
    contrast=patch[:,:,1:]-patch[:,:,1:].mean(-1,keepdim=True)
    delta=patch[:,:,1:]-patch[:,:,:-1]
    seq=torch.cat((contrast,delta),-1)/32
    proposal=blocks(torch.from_numpy(base).float()[:,None]-x[:,-1:]).squeeze(2)/32
    return seq,proposal

# %% mamba
class MambaBlock(nn.Module):
    def __init__(self, d, n=8):
        super().__init__()
        h = 2*d
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d,2*h)
        self.conv = nn.Conv1d(h,h,4,padding=3,groups=h)
        self.select = nn.Linear(h,2*n+2,bias=False)
        self.step = nn.Linear(2,h)
        nn.init.constant_(self.step.bias,-3.)
        self.logA = nn.Parameter(torch.arange(1,n+1.).log().repeat(h,1))
        self.skip = nn.Parameter(torch.ones(h))
        self.out = nn.Linear(h,d)

    def forward(self,x):
        u, gate = self.project(self.norm(x)).chunk(2,-1)
        u = F.silu(self.conv(u.transpose(1,2))[:,:,:x.size(1)].transpose(1,2))
        n = self.logA.size(1)
        r,b,c = self.select(u).split([2,n,n],-1)
        dt = F.softplus(self.step(r))
        A = -self.logA.exp()
        state = u.new_zeros(len(x),u.size(-1),n)
        outputs = []
        for t in range(x.size(1)):
            delta = dt[:,t,:,None]
            state = (delta*A).exp()*state + delta*u[:,t,:,None]*b[:,t,None,:]
            outputs.append((state*c[:,t,None,:]).sum(-1))
        y = torch.stack(outputs,1) + self.skip*u
        return x + self.out(y*F.silu(gate))

# %% models
class PatchForecaster(nn.Module):
    def __init__(self,kind,width=32):
        super().__init__()
        self.kind=kind
        self.embed=nn.Linear(2*(BLOCK+2)**2,width)
        if kind in ['RNN','LSTM']:
            self.core=getattr(nn,kind)(width,width,batch_first=True)
        elif kind=='Transformer':
            self.positions=nn.Parameter(.05*torch.randn(1,PAST-1,width))
            self.core=nn.TransformerEncoderLayer(width,4,2*width,dropout=.05,batch_first=True)
        elif kind=='Mamba':
            self.core=MambaBlock(width,n=4)
        else:
            raise ValueError(kind)
        self.head=nn.Sequential(nn.Linear(width+BLOCK**2,48),nn.SiLU(),nn.Linear(48,BLOCK**2))
        # Initially all four networks reproduce optical flow exactly.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,seq,proposal):
        z=self.embed(seq)
        if self.kind in ['RNN','LSTM']:
            z,_=self.core(z)
        elif self.kind=='Transformer':
            z=self.core(z+self.positions)
        else:
            z=self.core(z)
        return self.head(torch.cat((z[:,-1],proposal),-1))

# %% inference
@torch.no_grad()
def predict_step(history,model):
    """Only the five known frames enter this function."""
    if model=='Repeat':
        return history[:,-1].copy()
    base=warp(history)
    if model=='Flow':
        return base
    seq,proposal=features(history,base)
    delta=model(seq.flatten(0,1).to(DEVICE),proposal.flatten(0,1).to(DEVICE))
    y=torch.from_numpy(base).float()+32*combine(delta.cpu())
    return y.round().clamp(0,255).byte().numpy()

def rollout(history,model,steps=FUTURE):
    if history.dtype!=np.uint8 or history.shape[1:]!=(PAST,HEIGHT,WIDTH):
        raise ValueError('Expected a uint8 batch with exactly five grayscale frames each')
    if not 1<=steps<=FUTURE:
        raise ValueError('Use 1 to 5 forecast steps')
    if isinstance(model,nn.Module):
        model.eval()
    frames=[]
    for _ in range(steps):
        y=np.concatenate([predict_step(history[i:i+48],model) for i in range(0,len(history),48)])
        frames.append(y)
        history=np.concatenate((history[:,1:],y[:,None]),1)
    return np.stack(frames,1)

def load_model(name,root=OUT):
    if name in ['Flow','Repeat']:
        return name
    net=PatchForecaster(name)
    net.load_state_dict(torch.load(Path(root)/(name+'.pt'),map_location='cpu',weights_only=True))
    return net.to(DEVICE).eval()

# %% training
def training_pairs(train):
    # Keep 32 patches with large past changes plus 32 sampled from the rest per window.
    rng=np.random.default_rng(SEED)
    batches=[]
    for i in range(0,len(train),64):
        chunk=train[i:i+64]
        x=chunk[:,:PAST]
        base=warp(x)
        seq,prop=features(x,base)
        change=seq[:,:,:,36:].abs().mean((2,3)).numpy()
        order=np.argsort(-change,axis=1)
        ids=np.stack([np.r_[r[:32],rng.choice(r[32:],32,replace=False)] for r in order])
        target=blocks(torch.from_numpy(chunk[:,PAST:PAST+1]).float()-torch.from_numpy(base)[:,None])
        ix=(np.arange(len(x))[:,None],ids)
        batches.append([a[ix].flatten(0,1) for a in (seq,prop,target.squeeze(2)/32)])
    return [torch.cat(items).to(DEVICE) for items in zip(*batches)]

@torch.no_grad()
def validation_rmse(net,valid):
    # Every validation patch contributes equally. No test data used here.
    preds=rollout(valid[:,:PAST],net,steps=1)
    return float(np.sqrt(np.mean((preds[:,0].astype('float32')-valid[:,PAST])**2)))

def fit(clips,meta):
    OUT.mkdir(exist_ok=True)
    train=clips[meta.split=='train']
    valid=clips[meta.split=='validation']
    seq,prop,target=training_pairs(train)
    log=[]
    for kind in MODELS:
        torch.manual_seed(SEED)
        net=PatchForecaster(kind).to(DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        best=float('inf')
        generator=torch.Generator().manual_seed(SEED)
        for epoch in range(1,EPOCHS+1):
            net.train()
            total=0.
            for ids in torch.randperm(len(seq),generator=generator).split(1024):
                ix=ids.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                loss=F.mse_loss(net(seq[ix],prop[ix]),target[ix])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total+=loss.detach().item()*len(ids)
            score=validation_rmse(net,valid)
            log.append([kind,epoch,(total/len(seq))**.5*32,score,sum(p.numel() for p in net.parameters())])
            if score<best:
                best=score
                torch.save(net.state_dict(),OUT/(kind+'.pt'))
            print(f'{kind:12} {epoch:2} | validation RMSE {score:.3f}',flush=True)
    history=pd.DataFrame(log,columns=['method','epoch','train_patch_rmse','val_rmse','parameters'])
    selected=history.loc[history.val_rmse.idxmin(),'method']
    history.to_csv(OUT/'history.csv',index=False)
    meta.to_csv(OUT/'windows.csv',index=False)
    config=dict(selected=selected,seed=SEED,epochs=EPOCHS,torch=str(torch.__version__),
                device=str(DEVICE),past=PAST,future=FUTURE,height=HEIGHT,width=WIDTH)
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    return history,selected

# %% evaluation
def score_frames(prediction,truth,last,method,ids):
    error=prediction.astype('float32')-truth
    changed=np.abs(truth.astype('float32')-last[:,None])>=12
    return pd.DataFrame(dict(id=np.repeat(ids,FUTURE),method=method,
        step=np.tile(np.arange(1,FUTURE+1),len(truth)),
        mse=(error**2).mean((2,3)).ravel(),mae=np.abs(error).mean((2,3)).ravel(),
        changed_count=changed.sum((2,3)).ravel(),
        changed_abs=(np.abs(error)*changed).sum((2,3)).ravel()))

def summarize(scores,group=('method','step')):
    table=scores.groupby(list(group),sort=False).agg(
        mse=('mse','mean'),mae=('mae','mean'),n_frames=('id','size'),
        changed_abs=('changed_abs','sum'),changed_count=('changed_count','sum')).reset_index()
    table['rmse']=np.sqrt(table.mse)
    table['psnr_db']=20*np.log10(255/table.rmse.clip(lower=1e-12))
    table['changed_mae']=table.changed_abs/table.changed_count.replace(0,np.nan)
    return table.drop(columns=['changed_abs'])

def evaluate(clips,meta):
    test=meta[meta.split=='test'].reset_index(drop=True)
    windows=clips[meta.split=='test']
    past,truth=windows[:,:PAST],windows[:,PAST:]
    rows=[]
    preds={}
    for name in METHODS:
        print('Forecasting',name,flush=True)
        preds[name]=rollout(past,load_model(name))
        rows.append(score_frames(preds[name],truth,past[:,-1],name,test.id))
    scores=pd.concat(rows,ignore_index=True).merge(test[['id','action','person']],on='id',validate='many_to_one')
    table=summarize(scores)
    scores.to_csv(OUT/'errors.csv',index=False)
    table.to_csv(OUT/'metrics.csv',index=False)
    summarize(scores,('method','step','action')).to_csv(OUT/'by_action.csv',index=False)
    return table,scores,preds

# %% figures
def plots(history,table):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    colors=['#8691a5','#182e4b','#dc7322','#008579','#3850d2','#aa3a74']
    for name,color in zip(METHODS,colors):
        h=history[history.method==name]
        if len(h):
            axs[0].plot(h.epoch,h.val_rmse,color=color,label=name)
        row=table[table.method==name]
        for ax,col in zip(axs[1:],['rmse','changed_mae']):
            ax.plot(row.step*40,row[col],'.-' if name in MODELS else 'o--',
                    color=color,label=name,markersize=4)
            ax.set_xticks([40,80,120,160,200])
    for ax,title,label in zip(axs,['Validation RMSE at 40 ms','Test RMSE','Test MAE on changed pixels'],
                              ['Training epoch','Forecast horizon (ms)','Forecast horizon (ms)']):
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.set_xlabel(label)
        ax.grid(alpha=.18)
        ax.spines[['right','top']].set_visible(False)
    axs[1].legend(fontsize=8,frameon=False)
    fig.savefig(OUT/'metrics.png',dpi=155,bbox_inches='tight')
    return fig

def filmstrip(past,truth,predictions,selected,index):
    import matplotlib.pyplot as plt
    prediction=predictions[selected][index]
    err=np.abs(prediction.astype(float)-truth[index])
    fig,axes=plt.subplots(5,FUTURE,figsize=(11,8.6),layout='constrained')
    rows=[('Input',past[index]),('Actual',truth[index]),('Flow',predictions['Flow'][index]),
          (selected,prediction),('Error',err)]
    for i,(label,frames) in enumerate(rows):
        for j,frame in enumerate(frames):
            ax=axes[i,j]
            ax.imshow(frame,cmap='inferno' if i==4 else 'gray',vmin=0,vmax=60 if i==4 else 255)
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0:
                ax.set_ylabel(label,rotation=0,ha='right',labelpad=8,fontweight='bold')
            if i in [0,1]:
                ax.set_title(f'{(j-PAST+1 if i==0 else j+1)*40:+d} ms',fontsize=10)
    return fig

# %% examples
def save_examples(clips,meta,predictions):
    # Three predetermined examples per action, one per person. No filtering on error.
    test=meta[meta.split=='test'].reset_index(drop=True)
    ids=test[(test.person.isin([2,6,9])) & (test.scene=='d1') & test.id.str.endswith('_1')].index
    assert len(ids)==18
    test.loc[ids].to_csv(OUT/'examples.csv',index=False)
    windows=clips[meta.split=='test'][ids]
    np.savez_compressed(OUT/'examples.npz',past=windows[:,:PAST],truth=windows[:,PAST:],
                        **{m:p[ids] for m,p in predictions.items()})

# %% run
if __name__=='__main__':
    clips,meta=dataset()
    history,selected=fit(clips,meta)
    table,scores,predictions=evaluate(clips,meta)
    print(table[['method','step','rmse','psnr_db','changed_mae']].round(3))
    plots(history,table)

    save_examples(clips,meta,predictions)
