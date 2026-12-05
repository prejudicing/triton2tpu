"""NCHW grouped/dilated convolution and general fixed-window pooling."""
import triton
import triton.language as tl
import triton2tpu as t

@t.kernel(outputs='Z')
@triton.jit
def conv(X,W,B,Z,N:tl.constexpr,CI:tl.constexpr,CO:tl.constexpr,HI:tl.constexpr,WI:tl.constexpr,
         HO:tl.constexpr,WO:tl.constexpr,KH:tl.constexpr,KW:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,
         PT:tl.constexpr,PL:tl.constexpr,PB:tl.constexpr,PR:tl.constexpr,DH:tl.constexpr,DW:tl.constexpr,
         GROUPS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    batch=i//(CO*HO*WO)
    oc=i//(HO*WO)%CO
    oh=i//WO%HO
    ow=i%WO
    group=oc//(CO//GROUPS)
    acc=tl.full((BLOCK,),0,tl.float32)
    for ic in range(CI//GROUPS):
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                ih=oh*SH+kh*DH-PT
                iw=ow*SW+kw*DW-PL
                x=tl.load(X+((batch*CI+group*(CI//GROUPS)+ic)*HI+ih)*WI+iw,
                          (i<N*CO*HO*WO)&(ih>=0)&(ih<HI)&(iw>=0)&(iw<WI),other=0).to(tl.float32)
                w=tl.load(W+((oc*(CI//GROUPS)+ic)*KH+kh)*KW+kw,i<N*CO*HO*WO,other=0).to(tl.float32)
                acc=acc+x*w
    bias=tl.load(B+oc,i<N*CO*HO*WO,other=0).to(tl.float32)
    tl.store(Z+i,acc+bias,i<N*CO*HO*WO)

def convolution(x,weights,*,strides=(1,1),pads=(0,0,0,0),dilations=(1,1),groups=1):
    n,ci,hi,wi=x.shape
    w=t.parameter(weights['w'],name='w',dtype=x.dtype)
    b=t.parameter(weights['b'],name='b',role='bias',dtype=x.dtype)
    co,_,kh,kw=w.shape
    sh,sw=strides;pt,pl,pb,pr=pads;dh,dw=dilations
    ho=(hi+pt+pb-(kh-1)*dh-1)//sh+1
    wo=(wi+pl+pr-(kw-1)*dw-1)//sw+1
    z=t.empty((n,co,ho,wo),x.dtype)
    conv[(triton.cdiv(z.numel(),64),)](x,w,b,z,n,ci,co,hi,wi,ho,wo,kh,kw,sh,sw,pt,pl,pb,pr,dh,dw,groups,64)
    return z

def asymmetric_conv(x,weights):return convolution(x,weights,strides=(2,3),pads=(1,2,0,1),dilations=(2,1))
def grouped_conv(x,weights):return convolution(x,weights,pads=(1,1,1,1),groups=2)
def depthwise_conv(x,weights):return convolution(x,weights,pads=(1,1,1,1),groups=x.shape[1])
def pointwise_conv(x,weights):return convolution(x,weights)

@t.kernel(outputs='Z')
@triton.jit
def pool(X,Z,N:tl.constexpr,C:tl.constexpr,HI:tl.constexpr,WI:tl.constexpr,HO:tl.constexpr,WO:tl.constexpr,
         KH:tl.constexpr,KW:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,PT:tl.constexpr,PL:tl.constexpr,
         PB:tl.constexpr,PR:tl.constexpr,AVERAGE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    channel=i//(HO*WO)
    oh=i//WO%HO;ow=i%WO
    if AVERAGE:acc=tl.full((BLOCK,),0,tl.float32)
    else:acc=tl.full((BLOCK,),-float('inf'),tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ih=oh*SH+kh-PT;iw=ow*SW+kw-PL
            value=tl.load(X+channel*HI*WI+ih*WI+iw,(i<N*C*HO*WO)&(ih>=0)&(ih<HI)&(iw>=0)&(iw<WI),other=0 if AVERAGE else -float('inf')).to(tl.float32)
            if AVERAGE:acc=acc+value
            else:acc=tl.maximum(acc,value)
    if AVERAGE:acc=acc/(KH*KW)
    tl.store(Z+i,acc,i<N*C*HO*WO)

def pool_call(x,average):
    n,c,hi,wi=x.shape;kh,kw=2,3;sh,sw=2,1;pt,pl,pb,pr=1,1,0,1
    ho=(hi+pt+pb-kh)//sh+1;wo=(wi+pl+pr-kw)//sw+1
    z=t.empty((n,c,ho,wo),x.dtype)
    pool[(triton.cdiv(z.numel(),64),)](x,z,n,c,hi,wi,ho,wo,kh,kw,sh,sw,pt,pl,pb,pr,average,64)
    return z

def max_pool(x):return pool_call(x,False)
def avg_pool(x):return pool_call(x,True)
