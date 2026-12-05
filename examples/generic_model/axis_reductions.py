"""Single-kernel static-axis reductions and norms over arbitrary positive views."""
import triton
import triton.language as tl
import triton2tpu as t

@triton.jit
def expression(x,mask,axis:tl.constexpr,extent:tl.constexpr,mode:tl.constexpr):
    if mode==0 or mode==2:
        y=tl.sum(tl.where(mask,x,0),axis)
        if mode==2:y=y/extent
    elif mode==1:
        y=tl.max(tl.where(mask,x,-float('inf')),axis)
    elif mode==3:
        z=tl.where(x>0,x*x,x+1)
        y=tl.sum(tl.where(mask,z,0),axis)
    elif mode==4 or mode==5:
        if mode==4:
            mean=tl.sum(tl.where(mask,x,0),axis,keep_dims=True)/extent
            d=x-mean
        else:d=x
        var=tl.sum(tl.where(mask,d*d,0),axis,keep_dims=True)/extent
        y=d*tl.rsqrt(var+1.e-5)
    else:
        z=tl.where(mask,x,-float('inf'))
        maximum=tl.max(z,axis,keep_dims=True)
        e=tl.exp(z-maximum)
        y=e/tl.sum(e,axis,keep_dims=True)
    return y

@t.kernel(outputs='Z',block='BA')
@triton.jit
def reduce2d(X,G,B,Z,M:tl.constexpr,N:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,
             BA:tl.constexpr,BB:tl.constexpr,AXIS:tl.constexpr,MODE:tl.constexpr,TRANS:tl.constexpr):
    a=tl.arange(0,BA);b=tl.arange(0,BB)
    mask=(a[:,None]<M)&(b[None,:]<N)
    x=tl.load(X+a[:,None]*S0+b[None,:]*S1,mask,other=0).to(tl.float32)
    if TRANS:
        x=tl.trans(x);mask=tl.trans(mask)
        D0:tl.constexpr=N;D1:tl.constexpr=M;DA:tl.constexpr=BB;DB:tl.constexpr=BA
    else:
        D0:tl.constexpr=M;D1:tl.constexpr=N;DA:tl.constexpr=BA;DB:tl.constexpr=BB
    extent:tl.constexpr=D0 if AXIS==0 else D1
    y=expression(x,mask,AXIS,extent,MODE)
    if MODE==4 or MODE==5:
        if AXIS==0:
            coord=tl.arange(0,DA)
            g=tl.load(G+coord,coord<extent,other=0).to(tl.float32)[:,None]
            bias=tl.load(B+coord,coord<extent,other=0).to(tl.float32)[:,None]
        else:
            coord=tl.arange(0,DB)
            g=tl.load(G+coord,coord<extent,other=0).to(tl.float32)[None,:]
            bias=tl.load(B+coord,coord<extent,other=0).to(tl.float32)[None,:]
        y=y*g+bias
    if MODE>=4:
        r=tl.arange(0,DA);c=tl.arange(0,DB)
        tl.store(Z+r[:,None]*D1+c[None,:],y,(r[:,None]<D0)&(c[None,:]<D1))
    else:
        if AXIS==0:
            i=tl.arange(0,DB);size:tl.constexpr=D1
        else:
            i=tl.arange(0,DA);size:tl.constexpr=D0
        tl.store(Z+i,y,i<size)

@t.kernel(outputs='Z',block='BA')
@triton.jit
def reduce3d(X,G,B,Z,A:tl.constexpr,C:tl.constexpr,D:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,
             BA:tl.constexpr,BB:tl.constexpr,BC:tl.constexpr,AXIS:tl.constexpr,MODE:tl.constexpr,TRANS:tl.constexpr):
    a=tl.arange(0,BA);b=tl.arange(0,BB);c=tl.arange(0,BC)
    mask=(a[:,None,None]<A)&(b[None,:,None]<C)&(c[None,None,:]<D)
    x=tl.load(X+a[:,None,None]*S0+b[None,:,None]*S1+c[None,None,:]*S2,mask,other=0).to(tl.float32)
    if TRANS:
        x=tl.trans(x,(2,0,1));mask=tl.trans(mask,(2,0,1))
        D0:tl.constexpr=D;D1:tl.constexpr=A;D2:tl.constexpr=C
        L0:tl.constexpr=BC;L1:tl.constexpr=BA;L2:tl.constexpr=BB
    else:
        D0:tl.constexpr=A;D1:tl.constexpr=C;D2:tl.constexpr=D
        L0:tl.constexpr=BA;L1:tl.constexpr=BB;L2:tl.constexpr=BC
    extent:tl.constexpr=D0 if AXIS==0 else D1 if AXIS==1 else D2
    y=expression(x,mask,AXIS,extent,MODE)
    if MODE==4 or MODE==5:
        if AXIS==0:
            i=tl.arange(0,L0);g=tl.load(G+i,i<extent,other=0).to(tl.float32)[:,None,None];bias=tl.load(B+i,i<extent,other=0).to(tl.float32)[:,None,None]
        elif AXIS==1:
            i=tl.arange(0,L1);g=tl.load(G+i,i<extent,other=0).to(tl.float32)[None,:,None];bias=tl.load(B+i,i<extent,other=0).to(tl.float32)[None,:,None]
        else:
            i=tl.arange(0,L2);g=tl.load(G+i,i<extent,other=0).to(tl.float32)[None,None,:];bias=tl.load(B+i,i<extent,other=0).to(tl.float32)[None,None,:]
        y=y*g+bias
    if MODE>=4:
        r=tl.arange(0,L0);s=tl.arange(0,L1);u=tl.arange(0,L2)
        tl.store(Z+r[:,None,None]*D1*D2+s[None,:,None]*D2+u[None,None,:],y,(r[:,None,None]<D0)&(s[None,:,None]<D1)&(u[None,None,:]<D2))
    else:
        if AXIS==0:
            r=tl.arange(0,L1);s=tl.arange(0,L2);R:tl.constexpr=D1;S:tl.constexpr=D2
        elif AXIS==1:
            r=tl.arange(0,L0);s=tl.arange(0,L2);R:tl.constexpr=D0;S:tl.constexpr=D2
        else:
            r=tl.arange(0,L0);s=tl.arange(0,L1);R:tl.constexpr=D0;S:tl.constexpr=D1
        tl.store(Z+r[:,None]*S+s[None,:],y,(r[:,None]<R)&(s[None,:]<S))

def apply(x,axis,mode,trans=False,g=None,b=None,keepdims=False):
    shape=x.shape[::-1] if trans and len(x.shape)==2 else (x.shape[2],x.shape[0],x.shape[1]) if trans else x.shape
    out_shape=shape if mode>=4 else tuple(1 if i==axis else n for i,n in enumerate(shape)) if keepdims else tuple(n for i,n in enumerate(shape) if i!=axis)
    z=t.empty(out_shape)
    params=(x,g if g is not None else x,b if b is not None else x,z)
    blocks=tuple(triton.next_power_of_2(n) for n in x.shape)
    if len(x.shape)==2:reduce2d[(1,)](*params,*x.shape,*x.strides,*blocks,axis,mode,trans)
    else:reduce3d[(1,)](*params,*x.shape,*x.strides,*blocks,axis,mode,trans)
    return z

def sum0(x):return apply(x,0,0)
def sum1(x):return apply(x,1,0)
def sum2(x):return apply(x,2,0)
def max0(x):return apply(x,0,1)
def max1(x):return apply(x,1,1)
def max2(x):return apply(x,2,1)
def mean0(x):return apply(x,0,2)
def mean1(x):return apply(x,1,2)
def mean2(x):return apply(x,2,2)
def where_sum0(x):return apply(x,0,3)
def where_sum1(x):return apply(x,1,3)
def where_sum2(x):return apply(x,2,3)
def norm0(x,g,b):return apply(x,0,4,g=g,b=b)
def norm1(x,g,b):return apply(x,1,4,g=g,b=b)
def norm2(x,g,b):return apply(x,2,4,g=g,b=b)
def rms0(x,g,b):return apply(x,0,5,g=g,b=b)
def rms1(x,g,b):return apply(x,1,5,g=g,b=b)
def rms2(x,g,b):return apply(x,2,5,g=g,b=b)
def softmax0(x):return apply(x,0,6)
def softmax1(x):return apply(x,1,6)
def softmax2(x):return apply(x,2,6)
def transpose_sum0(x):return apply(x,0,0,trans=True)
def transpose_sum1(x):return apply(x,1,0,trans=True)
def transpose_norm1(x,g,b):return apply(x,1,4,trans=True,g=g,b=b)
def transpose_softmax0(x):return apply(x,0,6,trans=True)
def keep_sum1(x):return apply(x,1,0,keepdims=True)

@t.kernel(outputs='Z',block='BK')
@triton.jit
def grouped(X,G,B,Z,A:tl.constexpr,K:tl.constexpr,C:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,
            BK:tl.constexpr,BC:tl.constexpr,MODE:tl.constexpr):
    a=tl.program_id(0)
    k=tl.arange(0,BK)
    c=tl.program_id(1)*BC+tl.arange(0,BC)
    mask=(k[:,None]<K)&(c[None,:]<C)
    x=tl.load(X+a*S0+k[:,None]*S1+c[None,:]*S2,mask,other=0).to(tl.float32)
    y=expression(x,mask,0,K,MODE)
    if MODE>=4:
        g=tl.load(G+k,k<K,other=0).to(tl.float32)[:,None]
        bias=tl.load(B+k,k<K,other=0).to(tl.float32)[:,None]
        tl.store(Z+a*K*C+k[:,None]*C+c[None,:],y*g+bias,mask)
    else:
        tl.store(Z+a*C+c,y,c<C)

def grouped_call(x,mode,g=None,b=None):
    a,k,c=x.shape;z=t.empty(x.shape if mode>=4 else (a,c))
    grouped[(a,triton.cdiv(c,8))](x,g if g is not None else x,b if b is not None else x,z,a,k,c,*x.strides,triton.next_power_of_2(k),8,mode)
    return z

def grouped_sum1(x):return grouped_call(x,0)
def grouped_norm1(x,g,b):return grouped_call(x,4,g,b)

def transpose_sum2(x):return apply(x,2,0,trans=True)

def transpose_max0(x):return apply(x,0,1,trans=True)

def transpose_max1(x):return apply(x,1,1,trans=True)

def transpose_max2(x):return apply(x,2,1,trans=True)

def transpose_mean0(x):return apply(x,0,2,trans=True)

def transpose_mean1(x):return apply(x,1,2,trans=True)

def transpose_mean2(x):return apply(x,2,2,trans=True)

def transpose_where_sum0(x):return apply(x,0,3,trans=True)

def transpose_where_sum1(x):return apply(x,1,3,trans=True)

def transpose_where_sum2(x):return apply(x,2,3,trans=True)

def transpose_norm0(x,g,b):return apply(x,0,4,trans=True,g=g,b=b)

def transpose_norm2(x,g,b):return apply(x,2,4,trans=True,g=g,b=b)

def transpose_rms0(x,g,b):return apply(x,0,5,trans=True,g=g,b=b)

def transpose_rms1(x,g,b):return apply(x,1,5,trans=True,g=g,b=b)

def transpose_rms2(x,g,b):return apply(x,2,5,trans=True,g=g,b=b)

def transpose_softmax1(x):return apply(x,1,6,trans=True)

def transpose_softmax2(x):return apply(x,2,6,trans=True)
