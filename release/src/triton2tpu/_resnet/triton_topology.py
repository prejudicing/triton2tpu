"""从第三阶段原样摘出 ResNet18 拓扑函数：48 kernel 调用 + 1 宿主 view。"""

def topology():
    layers = [('stem_conv','conv',['X'],(64,7,2,3)),
              ('stem_relu','relu',['stem_conv'],()),
              ('stem_pool','max',['stem_relu'],())]
    blocks = []
    source = 'stem_pool'
    for stage,co in enumerate((64,128,256,512),1):
        for index in range(2):
            name = f'layer{stage}_{index}'
            stride = 2 if stage > 1 and index == 0 else 1
            conv1,relu1,conv2 = name+'_conv1',name+'_relu1',name+'_conv2'
            skip = name+'_skip' if stride == 2 else source
            add,output = name+'_add',name+'_output'
            layers += [(conv1,'conv',[source],(co,3,stride,1)),
                       (relu1,'relu',[conv1],()),(conv2,'conv',[relu1],(co,3,1,1))]
            if stride == 2:
                layers.append((skip,'conv',[source],(co,1,2,0)))
            layers += [(add,'add',[conv2,skip],()),(output,'relu',[add],())]
            blocks.append(dict(name=name,input=source,conv1=conv1,conv2=conv2,
                               skip=skip,add=add,output=output,stride=stride))
            source = output
    layers += [('avg','avg',[source],()),('flatten','view',['avg'],()),
               ('logits','fc',['flatten'],(1000,))]
    return layers,blocks
