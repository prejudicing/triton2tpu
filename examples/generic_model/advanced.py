"""Composable last-axis reductions, affine norms, batched dot and attention."""
import math
import triton
import triton.language as tl
import triton2tpu as t

@t.kernel(outputs='Z')
@triton.jit
def rows(X,G,B,Z,C:tl.constexpr,BLOCK:tl.constexpr,MODE:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    x=tl.load(X+row*C+col,col<C,other=0).to(tl.float32)
    if MODE==0:
        m=tl.sum(x,0)/C
        d=x-m
        v=tl.sum(tl.where(col<C,d*d,0),0)/C
        y=d*tl.rsqrt(v+1.e-5)
    elif MODE==1:
        v=tl.sum(x*x,0)/C
        y=x*tl.rsqrt(v+1.e-5)
    elif MODE==2:
        y=tl.where(x>0,x*x,x+1)
        y=tl.sum(tl.where(col<C,y,0),0)
    elif MODE==3:
        y=tl.sum(x,0)
    elif MODE==4:
        y=tl.max(tl.where(col<C,x,-float('inf')),0)
    elif MODE==5:
        y=tl.sum(x,0)/C
    else:
        z=tl.where(col<C,x,-float('inf'))
        z=z-tl.max(z,0)
        e=tl.exp(z)
        y=e/tl.sum(e,0)
    if MODE==0 or MODE==1:
        g=tl.load(G+col,col<C,other=0).to(tl.float32)
        b=tl.load(B+col,col<C,other=0).to(tl.float32)
        y=y*g+b
    if MODE>=2 and MODE<=5:
        tl.store(Z+row,y)
    else:
        tl.store(Z+row*C+col,y,col<C)

def row_call(x,mode,g=None,b=None):
    reduced=2<=mode<=5
    shape=x.shape[:-1]+(1,) if reduced else x.shape
    z=t.empty(shape)
    rows[(math.prod(x.shape[:-1]),)](x,g if g is not None else x,b if b is not None else x,z,x.shape[-1],triton.next_power_of_2(x.shape[-1]),mode)
    return z

def layer_norm(x,g,b):return row_call(x,0,g,b)
def rms_norm(x,g,b):return row_call(x,1,g,b)
def masked_sum(x):return row_call(x,2)
def reduce_sum(x):return row_call(x,3)
def reduce_max(x):return row_call(x,4)
def reduce_mean(x):return row_call(x,5)
def softmax(x):return row_call(x,6)
def frozen_layer_norm(x,weights):
    g=t.parameter(weights['g'],name='g')
    b=t.parameter(weights['b'],name='b',role='bias')
    return layer_norm(x,g,b)

@t.kernel(outputs='Z',block='BM')
@triton.jit
def batch_dot(A,B,Z,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
              A0:tl.constexpr,A1:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,
              O1:tl.constexpr,TA:tl.constexpr,TB:tl.constexpr,
              BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    batch=tl.program_id(2)
    ai=(0 if A0==1 else batch//O1)*A1+(0 if A1==1 else batch%O1)
    bi=(0 if B0==1 else batch//O1)*B1+(0 if B1==1 else batch%O1)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for base in range(triton.cdiv(K,BK)):
        kk=base*BK+k
        if TA: ap=kk[None,:]*M+m[:,None]
        else: ap=m[:,None]*K+kk[None,:]
        if TB: bp=n[None,:]*K+kk[:,None]
        else: bp=kk[:,None]*N+n[None,:]
        a=tl.load(A+ai*M*K+ap,(m[:,None]<M)&(kk[None,:]<K),other=0)
        b=tl.load(B+bi*K*N+bp,(kk[:,None]<K)&(n[None,:]<N),other=0)
        acc=tl.dot(a,b,acc,input_precision='ieee')
    tl.store(Z+batch*M*N+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

def dot(a,b,ta=False,tb=False):
    ash=(1,)*(4-len(a.shape))+a.shape
    bsh=(1,)*(4-len(b.shape))+b.shape
    batch=tuple(max(x,y) for x,y in zip(ash[:2],bsh[:2]))
    m,k=a.shape[-1::-1][:2] if ta else a.shape[-2:]
    n=b.shape[-2] if tb else b.shape[-1]
    rank=max(len(a.shape),len(b.shape))
    z=t.empty((batch+(m,n))[-rank:])
    batch_dot[(triton.cdiv(m,16),triton.cdiv(n,16),math.prod(batch))](a,b,z,m,n,k,*ash[:2],*bsh[:2],batch[1],ta,tb,16,16,16)
    return z

def batch_matmul(a,b):return dot(a,b)
def batch_matmul_rt(a,b):return dot(a,b,tb=True)
def batch_matmul_lt(a,b):return dot(a,b,ta=True)

@t.kernel(outputs='Z')
@triton.jit
def scale_mask(X,Mask,Z,N:tl.constexpr,C:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<N,other=0)
    m=tl.load(Mask+i%C,i<N,other=0)
    tl.store(Z+i,x*SCALE+m,i<N)

def attention(q,k,v,mask):
    scores=dot(q,k,tb=True)
    scaled=t.empty(scores.shape)
    scale_mask[(triton.cdiv(scores.numel(),64),)](scores,mask,scaled,scores.numel(),scores.shape[-1],1/math.sqrt(q.shape[-1]),64)
    probabilities=softmax(scaled)
    return {'output':dot(probabilities,v),'probabilities':probabilities}

def reduce_squeeze(x):
    z=t.empty(x.shape[:-1])
    rows[(math.prod(x.shape[:-1]),)](x,x,x,z,x.shape[-1],triton.next_power_of_2(x.shape[-1]),3)
    return z

# Composition across a materialized layout kernel and a last-axis reduction.
from tensor_features import transpose, tile2d

def transpose_norm(x,g,b):
    return layer_norm(transpose(x),g,b)
