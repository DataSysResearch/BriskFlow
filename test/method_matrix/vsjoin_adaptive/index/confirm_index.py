from controls import *
owner=[('striped',0,0,0)]
if __name__=='__main__':
    run_matrix('guard',[(name,min(n,2049),w,th,p,s,17,1,owner+packs('row','eager','cyc'))
                 for name,(n,_,th,d) in cases.items() for w,p,s in [(0,1,1),(65,7,3),(513,16,2)]],1)
    run_matrix('clean',[(name,n,w,th,16,1,0,0,base+packs('','row','eager')+owner) for name,(n,w,th,d) in cases.items()],3)
