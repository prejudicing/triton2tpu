"""Only serialize explicit contracts; C++ performs all semantic analysis."""
def head_options(kind,c,*,finite=True,constants=True,contiguous=True):
    if kind=='view':
        return '--convert-contiguous-view-to-top=contiguous='+str(contiguous).lower()
    common={'grid':c['grid'][0],'block':c['block'],'disjoint-io':str(c['aliasing']=='disjoint').lower(),'layout':c['layout']}
    if kind=='linear':
        common.update({'input-features':c['input_shape'][1],'output-features':c['weight_shape'][0],
                       'weight-layout':c['weight_layout'],'constant-weights':str(constants).lower()})
        flag='--convert-ttir-linear-to-top='
    else:
        common.update({k:','.join(map(str,c[v])) for k,v in [('input-shape','input_shape'),('kernel-shape','kernel_shape'),('strides','strides'),('pads','pads')]})
        common['finite-values']=str(finite).lower();flag='--convert-ttir-pool-to-top='
    return flag+' '.join(f'{k}={v}' for k,v in common.items())
