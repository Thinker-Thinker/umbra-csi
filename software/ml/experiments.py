"""experiments.py act.npz -- extra comparisons: 5 vs 6 links, walking-vs-rest, presence, 3 classes,
and features calibrated against the first 60 s of each session's empty-room recording."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import features
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
z=np.load(sys.argv[1]); X,y,s,fi,t=z['X'],z['y'],z['session'],z['file_idx'],z['t']; cl=[str(c) for c in z['classes']]
def ev(Fx,yy,name):
    out=[]
    for tr,te in ((1,2),(2,1)):
        c=RandomForestClassifier(300,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=0).fit(Fx[s==tr],yy[s==tr])
        p=c.predict(Fx[s==te]); out.append(balanced_accuracy_score(yy[s==te],p))
    print(f"{name:55s} balanced acc 1->2 {100*out[0]:.1f}%  2->1 {100*out[1]:.1f}%"); return out
F6=features(X)
ev(F6,y,'4 classes, 6 links')
keep=[1,2,3,4,5]
F5=features(X[:,:,keep]); ev(F5,y,'4 classes, 5 links (N0<-N1 dropped)')
yb=(y==cl.index('walking')).astype(int); ev(F6,yb,'walking vs everything else')
yp=(y!=cl.index('empty')).astype(int); ev(F6,yp,'someone present vs empty')
ys=np.where(y==cl.index('walking'),2,np.where(y==cl.index('empty'),0,1)); ev(F6,ys,'empty / still person / walking (3 classes)')
ev(F5,ys,'empty / still person / walking, 5 links')
# per-link motion level per class and session (median of sd feature)
sd=X.std(1).mean(-1)   # N,L
print('\nmedian motion level (x1000) per link:  '+'  '.join(f'{a}<{b}' for a,b in z['links']))
for se in (1,2):
    for ci,c in enumerate(cl):
        m=(y==ci)&(s==se); print(f'  s{se} {c:9s}', np.round(1000*np.median(sd[m],0)).astype(int))

print('\n--- calibrated static features: window mean profile minus the session\'s empty-room reference (first 60 s of empty file) ---')
files=[str(f) for f in z['files']]
NB=16
def bands(A): return np.stack([A[...,i*118//NB:(i+1)*118//NB].mean(-1) for i in range(NB)],-1)
mp=bands(X.mean(1))            # N,L,NB mean profile per window
ref={}; calib=np.zeros(len(y),bool)
for se in (1,2):
    m=(s==se)&(y==cl.index('empty')); tt=t[m]; c=m.copy(); c[m]=tt<tt.min()+60
    ref[se]=mp[c].mean(0); calib|=c
D=np.stack([mp[i]-ref[s[i]] for i in range(len(y))])     # N,L,NB
dist=np.abs(D).mean(-1)   # N,L
print('median |profile - empty reference| x1000 per link (calibration windows excluded):')
for se in (1,2):
    for ci,c in enumerate(cl):
        m=(y==ci)&(s==se)&~calib; print(f'  s{se} {c:9s}', np.round(1000*np.median(dist[m],0)).astype(int))
Fc=np.concatenate([F6, np.abs(D).reshape(len(y),-1), dist, D.reshape(len(y),-1)],1)
Fc2=np.concatenate([F6, np.abs(D).reshape(len(y),-1), dist],1)
def ev2(Fx,yy,name,mask):
    out=[]
    for tr,te in ((1,2),(2,1)):
        a=(s==tr)&mask; b=(s==te)&mask
        c=RandomForestClassifier(300,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=0).fit(Fx[a],yy[a])
        p=c.predict(Fx[b]); out.append((balanced_accuracy_score(yy[b],p),confusion_matrix(yy[b],p)))
    print(f"{name:55s} balanced acc 1->2 {100*out[0][0]:.1f}%  2->1 {100*out[1][0]:.1f}%"); return out
nc=~calib
ev2(F6,y,'4 classes, motion only (same windows)',nc)
r=ev2(Fc2,y,'4 classes, motion + |delta from empty|',nc)
ev2(Fc,y,'4 classes, motion + signed delta',nc)
ev2(Fc2,yp,'present vs empty, with calibration',nc)
r3=ev2(Fc2,ys,'empty / still / walking, with calibration',nc)
print(cl); print(r[0][1]); print(r[1][1]); print('3-class'); print(r3[0][1]); print(r3[1][1])
