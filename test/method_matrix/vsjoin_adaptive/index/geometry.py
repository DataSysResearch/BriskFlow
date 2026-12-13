"""Offline feasibility, independent of throughput. First 512 rows per side fit shared pivots."""
from bench import cases,root,res,Path,os,csv
import numpy as np

def load(path,d):
    return np.fromfile(path,'<f4',offset=8).reshape(-1,d)

def dist(x,y):
    return np.sqrt(np.maximum(0.,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*(x@y.T)))

def fit(x,k):
    c=x[np.random.default_rng(17).choice(len(x),k,replace=False)].copy()
    for _ in range(10):
        j=dist(x,c).argmin(1)
        for i in np.unique(j): c[i]=x[j==i].mean(0)
    return c.astype('f').astype(float)

if __name__=='__main__':
    with open(res/'geometry.csv','w') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow('case side K theta hits ball_skip radial_skip pivot_skip probes scan recall'.split())
        for name,(n,w,theta,d) in cases.items():
            paths=[name+'_'+s+'.bin' for s in ('left','right')]
            train=np.vstack([load(Path(os.environ['RAW'])/p,d)[:512] for p in paths]).astype(float)
            test=[load(root/p,d)[:min(w,4096)].astype(float) for p in paths]
            for k in (16,64,256):
                c=fit(train,k);c.astype('<f4').tofile(root/(name+'.c'+str(k)))
                for side in (0,1):
                    x=test[side];q=test[1-side][np.linspace(0,len(x)-1,512).astype(int)]
                    D=dist(q,x);a=dist(q,c);b=dist(x,c);j=b.argmin(1);r=b.min(1)
                    m=np.zeros(k);np.maximum.at(m,j,r)
                    order=a.argsort(1).argsort(1)[:,j]
                    iq=a.argmin(1);delta=a[:,j]-r
                    pivot=np.maximum(delta,b[:,iq].T-a.min(1)[:,None])
                    for th in (theta,.975,.99):
                        R=-10*np.log(th);hit=D<=R;h=hit.sum()
                        ball=(a[:,j]-m[j]>R).mean();radial=(delta>R).mean();both=(pivot>R).mean()
                        assert not (pivot[hit]>R+1e-9).any()
                        for probes in (1,2,4,8,16,32,64,128):
                            if probes>=k:break
                            mask=order<probes
                            wr.writerow([name,side,k,th,h,ball,radial,both,probes,mask.mean(),mask[hit].mean() if h else ''])
                print(name,k,flush=True)
