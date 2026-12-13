from regimes import *
if __name__=='__main__':
    modes=base[:1]+[base[2]]+packs('','row')+[('all',0,16,-2),('ball',0,16,0),('tier',256,16,0),('shell',0,16,-1)]
    work=[(*planted(.45,'mix45'),16,1,0,0,modes)]
    # A sparse non-empty stream with an explicit recurring match every 64 ticks.
    name,n,w,th=planted(.63,'repeat63')
    x=np.memmap(root/(name+'_left.bin'),'<f4','r',offset=8,shape=(n,128))
    y=np.memmap(root/(name+'_right.bin'),'<f4','r+',offset=8,shape=(n,128))
    y[::64]=x[::64];y.flush();del y
    work.append((name,n,w,th,16,1,0,0,modes))
    run_matrix('sparse',work,3)
