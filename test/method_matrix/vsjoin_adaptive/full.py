from bench import *
ranks=dict(zip(cases,[32,128,192,128]))
if __name__=='__main__':
    suite('full',[cfg(name,k,t,sch,sync,impl=imp) for name,r in ranks.items() for k,t,sch,sync,imp in [
        (0,1,'stripe','bar','ref'),(0,1,'owner','bar','ref'),(0,1,'stripe','pipe','window'),
        (r,0,'stripe','pipe','window'),(r,1,'stripe','pipe','window'),(r,1,'stripe','bar','window'),
        (r,1,'queue','pipe','window'),(r,1,'cyclic','pipe','window')]],3)
