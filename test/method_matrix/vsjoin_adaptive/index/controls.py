from trials import *

def packs(*names):return [('pack1'+suffix,0,0,0) for suffix in names]
compare=base+packs('','row','eager','cyc','cyc_row','cyc_eager','cyc_late')
compare[-1]=('pack1cyc_late',1000000,0,0)
if __name__=='__main__':
    run_matrix('controls',[(name,n,w,th,16,1,0,0,compare) for name,(n,w,th,d) in cases.items()],3)
    run_matrix('scale',[(name,min(n,20000),W,th,p,1,0,0,base[:1]+packs('','row','cyc'))
        for name,(n,w,th,d) in cases.items() for W,p in [(256,16),(min(2048,w),16),(w,4)]],3)
