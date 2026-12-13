"""A planted positive control for spatial pruning plus a real threshold/window sweep."""
from controls import *
from geometry import fit

# The test rows are generated from a fresh draw of components and noise.
def planted(sigma,name):
    rng=np.random.default_rng(802);d=128;n=16384
    mu=np.linalg.qr(rng.normal(size=(d,16)))[0].T
    def rows(n):
        a=mu[rng.integers(0,16,n)]+rng.normal(size=(n,d))*sigma/np.sqrt(d)
        return (a/np.linalg.norm(a,axis=1)[:,None]).astype('<f4')
    train=rows(1024).astype(float)
    fit(train,16).astype('<f4').tofile(root/(name+'.c16'))
    np.linalg.eigh(np.cov(train.T))[1][:,::-1].T.copy().tofile(root/(name+'.basis'))
    for side in ('left','right'):
        with open(root/(name+'_'+side+'.bin'),'wb') as f:
            np.array([n,d],'<u4').tofile(f);rows(n).tofile(f)
    cases[name]=(n,8192,.9548,d);ranks[name]=32
    return name,n,8192,.9548

if __name__=='__main__':
    modes=base[:1]+[base[2]]+packs('','row')+[('all',0,16,-2),('ball',0,16,0),('tier',256,16,0),('shell',0,16,-1)]
    work=[(*planted(sigma,label),16,1,0,0,modes) for sigma,label in [(.39,'mix39'),(.63,'mix63')]]
    work += [('sift50k',n,w,th,16,1,0,0,modes) for n,w,th in [(24000,12000,.975),(40000,32000,.975),(24000,12000,.965)]]
    run_matrix('regimes',work,3)
