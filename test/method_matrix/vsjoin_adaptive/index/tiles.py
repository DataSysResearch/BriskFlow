from trials import *
variants=[('pack0',0,0,0),('pack1',0,0,0),('pack2',0,0,0),('pack1_256',256,0,0),('pack1_late',1000000,0,0)]
if __name__=='__main__':
    run_matrix('pack',[(name,n,w,th,16,1,0,0,base+variants) for name,(n,w,th,d) in cases.items()],3)
    run_matrix('edges',[(name,min(n,2049),w,th,p,s,17,1,variants+[('tier',256,16,0),('shell64',17,64,-1)])
                 for name,(n,_,th,d) in cases.items() for w,p,s in [(0,1,1),(65,7,3),(513,16,2)]],1)
