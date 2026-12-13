from full import *
# Short and long service intervals, with all controls in the same binary.
suite('frontier',[cfg(name,ranks[name],1,'stripe',sync,n=4500,w=500,b=b,impl='slab') for name in ('sift50k','openai1536') for b in (1,4,32) for sync in ('bar','pipe')],5)
