"""Static broadcast/layouts, general predicates and explicit BF16 deployment policy."""
import triton
import triton.language as tl
import triton2tpu as t2t

@t2t.kernel(outputs='Z')
@triton.jit
def flat(X, Y, Z, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<N,other=0).to(tl.float32)
    if MODE == 0:
        y=tl.load(Y+i%C,i<N,other=0).to(tl.float32)
        z=x+y
    else:
        y=tl.load(Y+i,i<N,other=0).to(tl.float32)
        if MODE == 1: z=x+y
        elif MODE == 2: z=tl.where(x>y,x+y,x*y)
        elif MODE == 3: z=(x>y).to(tl.float32)
        elif MODE == 4: z=(x>=y).to(tl.float32)
        elif MODE == 5: z=(x<y).to(tl.float32)
        elif MODE == 6: z=(x<=y).to(tl.float32)
        elif MODE == 7: z=(x==y).to(tl.float32)
        elif MODE == 8: z=(x!=y).to(tl.float32)
        elif MODE == 9: z=tl.where((x>0)&(y<1),x+y,x*y)
        elif MODE == 10: z=tl.where((x>0)|(y<1),x+y,x*y)
        elif MODE == 11: z=tl.where((x>0)^(y<1),x+y,x*y)
        elif MODE == 12: z=(x>y)
        elif MODE == 13: z=x.to(tl.float16).to(tl.float32)
        elif MODE == 14: z=x.to(tl.bfloat16).to(tl.float32)
        else: z=(x+y)*x
    tl.store(Z+i,z,i<N)

@t2t.kernel(outputs='Z',block='BM')
@triton.jit
def tile2d(X, Y, Z, M: tl.constexpr,N: tl.constexpr,SM: tl.constexpr,SN: tl.constexpr,
           BM: tl.constexpr,BN: tl.constexpr,MODE: tl.constexpr):
    r=tl.program_id(0)*BM+tl.arange(0,BM)
    c=tl.program_id(1)*BN+tl.arange(0,BN)
    if MODE == 1:
        a=tl.load(X+r,r<M,other=0)[:,None]
        b=tl.load(Y+c,c<N,other=0)[None,:]
        z=a+b
    else:
        z=tl.load(X+r[:,None]*SM+c[None,:]*SN,(r[:,None]<M)&(c[None,:]<N),other=0)
    if MODE == 2:
        tl.store(Z+c[None,:]*M+r[:,None],z,(r[:,None]<M)&(c[None,:]<N))
    elif MODE == 3:
        z=tl.trans(z)
        tl.store(Z+c[:,None]*M+r[None,:],z,(c[:,None]<N)&(r[None,:]<M))
    else:
        tl.store(Z+r[:,None]*N+c[None,:],z,(r[:,None]<M)&(c[None,:]<N))


def run_flat(x,y,mode,dtype='float32'):
    z=t2t.empty(x.shape,dtype)
    flat[(triton.cdiv(x.numel(),64),)](x,y,z,x.numel(),x.shape[-1],64,mode)
    return z

def add_bias(x,bias): return run_flat(x,bias,0)
def add(x,y): return run_flat(x,y,1)
def general_where(x,y): return run_flat(x,y,2)
def greater(x,y): return run_flat(x,y,3)
def greater_equal(x,y): return run_flat(x,y,4)
def less(x,y): return run_flat(x,y,5)
def less_equal(x,y): return run_flat(x,y,6)
def equal(x,y): return run_flat(x,y,7)
def not_equal(x,y): return run_flat(x,y,8)
def logical_and(x,y): return run_flat(x,y,9)
def logical_or(x,y): return run_flat(x,y,10)
def logical_xor(x,y): return run_flat(x,y,11)
def boolean_output(x,y): return run_flat(x,y,12,'bool')
def cast_f16(x): return run_flat(x,x,13)
def cast_bf16(x): return run_flat(x,x,14)
def fp32_accumulate(x,y): return run_flat(x,y,15)

def run_tile(x,y,mode):
    m,n=x.shape
    z=t2t.empty((n,m) if mode in (2,3) else x.shape,x.dtype)
    tile2d[(triton.cdiv(m,4),triton.cdiv(n,8))](x,y,z,m,n,x.stride(0),x.stride(1),4,8,mode)
    return z

def strided_copy(x): return run_tile(x,x,0)
def transpose(x): return run_tile(x,x,2)
def transpose_local(x): return run_tile(x,x,3)

def outer_add(a,b):
    m,n=a.shape[0],b.shape[-1]
    z=t2t.empty((m,n))
    tile2d[(triton.cdiv(m,4),triton.cdiv(n,8))](a,b,z,m,n,0,0,4,8,1)
    return z

@t2t.kernel(outputs='Z')
@triton.jit
def transpose3(X,Z,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<64,other=0)
    x=tl.reshape(x,(4,4,4))
    x=tl.trans(x,(2,0,1))
    z=tl.reshape(x,(64,))
    tl.store(Z+i,z,i<64)

def rank3_transpose(x):
    z=t2t.empty((4,4,4),x.dtype)
    transpose3[(1,)](x,z,64)
    return z

def half_output(x,y): return run_flat(x,y,1,'float16')
def bf16_output(x,y): return run_flat(x,y,1,'bfloat16')
