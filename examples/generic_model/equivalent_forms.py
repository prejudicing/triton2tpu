"""Real Triton examples with renamed parameters and equivalent indexing/loops.

These are source programs for testing the C++ compiler, not a translation layer.
"""
import math
import triton
import triton.language as tl
import triton2tpu as t
from spatial_extended import conv, pool

@t.kernel(outputs='destination',block='lanes')
@triton.jit
def renamed_conv(images,filters,offsets,destination,
                 batches:tl.constexpr,in_channels:tl.constexpr,out_channels:tl.constexpr,
                 height:tl.constexpr,width:tl.constexpr,out_height:tl.constexpr,out_width:tl.constexpr,
                 window_rows:tl.constexpr,window_cols:tl.constexpr,step_rows:tl.constexpr,step_cols:tl.constexpr,
                 border_top:tl.constexpr,border_left:tl.constexpr,dilate_rows:tl.constexpr,dilate_cols:tl.constexpr,
                 groups:tl.constexpr,lanes:tl.constexpr,form:tl.constexpr):
    if form==1:i=(tl.program_id(0)<<6)+tl.arange(0,lanes)
    else:i=tl.arange(0,lanes)+lanes*tl.program_id(0)
    count=batches*out_channels*out_height*out_width
    batch=i//(out_channels*out_height*out_width)
    channel=(i//(out_height*out_width))%out_channels
    row=(i//out_width)%out_height;col=i%out_width
    channels=in_channels//groups
    group=channel//(out_channels//groups)
    acc=tl.full((lanes,),0,tl.float32)
    for cursor in range(5,5+2*channels,2):
        ic=(cursor-5)//2
        for rr in tl.static_range(window_rows):
            for cc in tl.static_range(window_cols):
                if form==2:r=window_rows-1-rr;c=window_cols-1-cc
                else:r=rr;c=cc
                y=step_rows*row-border_top+dilate_rows*r
                x=step_cols*col-border_left+dilate_cols*c
                if form==1:
                    active=~((i>=count)|(y<0)|(height<=y)|(x<0)|(width<=x))
                    address=(batch*in_channels+group*channels+ic)*(height*width)+width*y+x
                elif form==2:
                    active=(i<count)&(y.to(tl.uint32)<height)&(x.to(tl.uint32)<width)
                    address=((batch*in_channels+group*channels+ic)*height+y)*width+x
                else:
                    active=(i<=count-1)&(0<=y)&(height>y)&(0<=x)&(width>x)
                    address=((batch*in_channels+group*channels+ic)*height+y)*width+x
                a=tl.load(images+address,active,other=0).to(tl.float32)
                b=tl.load(filters+((channel*channels+ic)*window_rows+r)*window_cols+c,count>i,other=0).to(tl.float32)
                if form==2:acc=b*a+acc
                else:acc=acc+a*b
    bias=tl.load(offsets+channel,i<count,other=0).to(tl.float32)
    tl.store(destination+i,bias+acc,i<count)


def convolution(x,weights,form=0,border_left=2):
    n,ci,h,w=x.shape
    filt=t.parameter(weights['w'],name='w',dtype=x.dtype)
    bias=t.parameter(weights['b'],name='b',role='bias',dtype=x.dtype)
    co,cc,kh,kw=filt.shape;group=ci//cc
    sh,sw,pt,pl,pb,pr,dh,dw=2,3,1,border_left,0,1,2,1
    oh=(h+pt+pb-(kh-1)*dh-1)//sh+1;ow=(w+pl+pr-(kw-1)*dw-1)//sw+1
    z=t.empty((n,co,oh,ow),x.dtype)
    renamed_conv[(triton.cdiv(z.numel(),64),)](x,filt,bias,z,n,ci,co,h,w,oh,ow,kh,kw,sh,sw,pt,pl,dh,dw,group,64,form)
    return z

def conv_renamed(x,weights):return convolution(x,weights,0)
def conv_shift_mask(x,weights):return convolution(x,weights,1)
def conv_reordered(x,weights):return convolution(x,weights,2)

@t.kernel(outputs='destination',block='lanes')
@triton.jit
def renamed_pool(images,destination,batches:tl.constexpr,channels:tl.constexpr,height:tl.constexpr,width:tl.constexpr,
                 out_height:tl.constexpr,out_width:tl.constexpr,window_rows:tl.constexpr,window_cols:tl.constexpr,
                 step_rows:tl.constexpr,step_cols:tl.constexpr,border_top:tl.constexpr,border_left:tl.constexpr,
                 average:tl.constexpr,lanes:tl.constexpr):
    i=(tl.program_id(0)<<6)+tl.arange(0,lanes)
    nc=i//(out_height*out_width);row=i//out_width%out_height;col=i%out_width
    count=batches*channels*out_height*out_width
    if average:acc=tl.full((lanes,),0,tl.float32)
    else:acc=tl.full((lanes,),-float('inf'),tl.float32)
    for rr in tl.static_range(window_rows):
        for cc in tl.static_range(window_cols):
            y=row*step_rows+(window_rows-1-rr)-border_top
            x=col*step_cols+(window_cols-1-cc)-border_left
            valid=~((i>=count)|(y<0)|(y>=height)|(x<0)|(x>=width))
            v=tl.load(images+nc*(height*width)+y*width+x,valid,other=0 if average else -float('inf')).to(tl.float32)
            if average:acc=v+acc
            else:acc=tl.maximum(v,acc)
    if average:acc=acc/(window_rows*window_cols)
    tl.store(destination+i,acc,count>i)

def pool_call(x,average):
    n,c,h,w=x.shape;kh,kw,sh,sw,pt,pl,pb,pr=2,3,2,1,1,1,0,1
    oh=(h+pt+pb-kh)//sh+1;ow=(w+pl+pr-kw)//sw+1
    z=t.empty((n,c,oh,ow),x.dtype)
    renamed_pool[(triton.cdiv(z.numel(),64),)](x,z,n,c,h,w,oh,ow,kh,kw,sh,sw,pt,pl,average,64)
    return z

def max_pool_renamed(x):return pool_call(x,False)
def avg_pool_renamed(x):return pool_call(x,True)

@t.kernel(outputs='destination',block='tile_rows')
@triton.jit
def transposed_dot(left,right,destination,rows:tl.constexpr,cols:tl.constexpr,depth:tl.constexpr,
                   tile_rows:tl.constexpr,tile_cols:tl.constexpr,tile_depth:tl.constexpr,form:tl.constexpr):
    r=tl.program_id(0)*tile_rows+tl.arange(0,tile_rows)
    c=tl.program_id(1)*tile_cols+tl.arange(0,tile_cols)
    k=tl.arange(0,tile_depth)
    acc=tl.full((tile_rows,tile_cols),0,tl.float32)
    for cursor in range(3,3+2*triton.cdiv(depth,tile_depth),2):
        kk=(cursor-3)//2*tile_depth+k
        if form==0:
            a=tl.load(left+r[:,None]*depth+kk[None,:],(r[:,None]<rows)&(kk[None,:]<depth),other=0)
            b=tl.load(right+c[None,:]*depth+kk[:,None],(kk[:,None]<depth)&(c[None,:]<cols),other=0)
        else:
            if form==2:
                am=~((r[None,:]>=rows)|(kk[:,None]>=depth))
                bm=~((kk[None,:]>=depth)|(c[:,None]>=cols))
            else:
                am=(r[None,:]<rows)&(kk[:,None]<depth)
                bm=(kk[None,:]<depth)&(c[:,None]<cols)
            at=tl.load(left+r[None,:]*depth+kk[:,None],am,other=0)
            bt=tl.load(right+c[:,None]*depth+kk[None,:],bm,other=0)
            a=tl.trans(at);b=tl.trans(bt)
        acc=tl.dot(a,b,acc,input_precision='ieee')
    if form==2:mask=~((r[:,None]>=rows)|(c[None,:]>=cols))
    else:mask=(rows>r[:,None])&(cols>c[None,:])
    tl.store(destination+r[:,None]*cols+c[None,:],acc,mask)

def matmul(a,b,form,tile_cols=16):
    m,k=a.shape;n,_=b.shape;z=t.empty((m,n))
    transposed_dot[(triton.cdiv(m,16),triton.cdiv(n,tile_cols))](a,b,z,m,n,k,16,tile_cols,16,form)
    return z

def matmul_address(a,b):return matmul(a,b,0)
def matmul_transpose(a,b):return matmul(a,b,1)


def matmul_transpose_wide(a,b):return matmul(a,b,1,32)

from spatial_extended import convolution as base_convolution, max_pool as max_pool_reference, avg_pool as avg_pool_reference
from advanced import dot as base_dot, batch_dot

def conv_reference(x,weights):
    return base_convolution(x,weights,strides=(2,3),pads=(1,2,0,1),dilations=(2,1),groups=x.shape[1]//weights['w'].shape[1])

def matmul_reference(a,b):return base_dot(a,b,tb=True)


def matmul_inverse_mask(a,b):return matmul(a,b,2)
def conv_wide_pad(x,weights):return convolution(x,weights,2,border_left=12)
def conv_wide_pad_reference(x,weights):
    return base_convolution(x,weights,strides=(2,3),pads=(1,12,0,1),dilations=(2,1),groups=x.shape[1]//weights['w'].shape[1])
