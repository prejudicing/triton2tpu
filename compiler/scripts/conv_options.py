"""Serialize the launch/deployment contract; semantic analysis stays in C++."""


def conv_options(contract, *, constants=True):
    options = {name:','.join(map(str,contract[key])) for name,key in
               [('input-shape','input_shape'), ('weight-shape','weight_shape'),
                ('strides','strides'), ('pads','pads'), ('dilations','dilations')]}
    options.update({'layout':contract['layout'], 'weight-layout':contract['weight_layout'],
                    'group':contract['group'], 'grid':contract['grid'][0], 'block':contract['block'],
                    'bias':str(contract['bias']).lower(),
                    'disjoint-io':str(contract['aliasing']=='disjoint').lower(),
                    'constant-weights':str(constants).lower(), 'print-proof':'true'})
    return '--convert-ttir-conv-to-top='+' '.join(f'{key}={value}' for key,value in options.items())
