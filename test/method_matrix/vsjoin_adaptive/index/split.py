from controls import *
if __name__=='__main__':
    modes=base+packs('','row','left','right','eager')
    # Input R takes one in stride ticks, and recovers halfway if flip is true.
    work=[(name,min(n,30000),w,th,16,s,0,flip,modes) for name,(n,w,th,d) in cases.items()
          for s,flip in [(16,0),(8,1)] if name!='nvd384']
    run_matrix('split',work,3)
