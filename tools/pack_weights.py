"""Turn the Depth Anything V2 Small ONNX export into the single file the app downloads.

  python3 tools/pack_weights.py depth_anything_v2_vits_dynamic.onnx model/depth-small-q8.bin

Big matrices are stored as 8-bit integers with one scale per output row (about 1% deviation
from the full-precision model). Everything else stays in half or full precision.

Source weights: https://github.com/fabio-sim/Depth-Anything-ONNX/releases (Apache-2.0)
"""
import json, struct, sys
import numpy as np
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1], sys.argv[2]
graph = onnx.load(src).graph
W = {t.name: numpy_helper.to_array(t) for t in graph.initializer}

# Linear layers were exported as anonymous MatMul constants. Find each one by the node that uses it.
linear = {}
for n in graph.node:
    if n.op_type == 'MatMul' and n.input[1] in W:
        linear[n.output[0]] = W[n.input[1]].T          # -> (out, in)
def lin(block, part):
    return linear[f'/blocks.{block}/{part}/MatMul_output_0']

out, payload = [], bytearray()
def align(n=4):
    while len(payload) % n: payload.append(0)
def put(name, a, kind):
    a = np.ascontiguousarray(a, np.float32)
    align()
    rec = {'n': name, 't': kind, 's': list(a.shape)}
    if kind == 'q8':
        rows = a.reshape(a.shape[0], -1)
        scale = np.abs(rows).max(1) / 127.0 + 1e-20
        rec['so'] = len(payload); payload.extend(scale.astype('<f4').tobytes())
        rec['o'] = len(payload); payload.extend(np.clip(np.round(rows / scale[:, None]), -127, 127).astype(np.int8).tobytes())
    else:
        rec['o'] = len(payload); payload.extend(a.astype('<f2' if kind == 'f16' else '<f4').tobytes())
    out.append(rec)

P = 'pretrained.'
put('patch.w', W[P + 'patch_embed.proj.weight'], 'q8'); put('patch.b', W[P + 'patch_embed.proj.bias'], 'f32')
put('cls', W[P + 'cls_token'].reshape(384), 'f32')
pos_name = [k for k, v in W.items() if v.shape == (1, 1369, 384)][0]
pos_cls = [k for k, v in W.items() if v.shape == (1, 1, 384) and k != P + 'cls_token']
put('pos', W[pos_name][0], 'f16')
# class-token position: baked in as the first row that gets concatenated with the resized grid
cat = [n for n in graph.node if n.op_type == 'Concat' and any('Reshape_2_output' in i for i in n.input)][0]
src_name = cat.input[0]
for n in graph.node:
    if n.op_type == 'Identity' and n.output[0] == src_name: src_name = n.input[0]
if src_name not in W:
    for n in graph.node:
        if n.output[0] == src_name and n.op_type == 'Constant': W[src_name] = numpy_helper.to_array(n.attribute[0].t)
print('class position from', src_name, W[src_name].shape, '| candidates', pos_cls)
put('poscls', W[src_name].reshape(384), 'f32')
for b in range(12):
    B = f'{P}blocks.{b}.'
    put(f'b{b}.n1.w', W[B + 'norm1.weight'], 'f32'); put(f'b{b}.n1.b', W[B + 'norm1.bias'], 'f32')
    put(f'b{b}.qkv.w', lin(b, 'attn/qkv'), 'q8');    put(f'b{b}.qkv.b', W[B + 'attn.qkv.bias'], 'f32')
    put(f'b{b}.proj.w', lin(b, 'attn/proj'), 'q8');  put(f'b{b}.proj.b', W[B + 'attn.proj.bias'], 'f32')
    put(f'b{b}.g1', W[B + 'ls1.gamma'], 'f32')
    put(f'b{b}.n2.w', W[B + 'norm2.weight'], 'f32'); put(f'b{b}.n2.b', W[B + 'norm2.bias'], 'f32')
    put(f'b{b}.fc1.w', lin(b, 'mlp/fc1'), 'q8');     put(f'b{b}.fc1.b', W[B + 'mlp.fc1.bias'], 'f32')
    put(f'b{b}.fc2.w', lin(b, 'mlp/fc2'), 'q8');     put(f'b{b}.fc2.b', W[B + 'mlp.fc2.bias'], 'f32')
    put(f'b{b}.g2', W[B + 'ls2.gamma'], 'f32')
put('norm.w', W[P + 'norm.weight'], 'f32'); put('norm.b', W[P + 'norm.bias'], 'f32')
H = 'depth_head.'
def conv(name, key, transpose=False, bias=True, kind='q8'):
    w = W[H + key + '.weight']
    put(name + '.w', w.transpose(1, 0, 2, 3) if transpose else w, kind)
    if bias: put(name + '.b', W[H + key + '.bias'], 'f32')
for i in range(4): conv(f'proj{i}', f'projects.{i}')
conv('up0', 'resize_layers.0', transpose=True); conv('up1', 'resize_layers.1', transpose=True); conv('down3', 'resize_layers.3')
for i in range(4): conv(f'rn{i + 1}', f'scratch.layer{i + 1}_rn', bias=False)
for r in (1, 2, 3, 4):
    for u in (1, 2):
        if r == 4 and u == 1: continue                 # unused in this network
        for c in (1, 2): conv(f'f{r}.u{u}.c{c}', f'scratch.refinenet{r}.resConfUnit{u}.conv{c}')
    conv(f'f{r}.out', f'scratch.refinenet{r}.out_conv')
conv('out1', 'scratch.output_conv1'); conv('out2', 'scratch.output_conv2.0', kind='f16'); conv('out3', 'scratch.output_conv2.2', kind='f32')
align()
header = json.dumps({'name': 'Depth Anything V2 Small', 'license': 'Apache-2.0', 'tensors': out}, separators=(',', ':')).encode()
header += b' ' * (-len(header) % 4)
with open(dst, 'wb') as f:
    f.write(struct.pack('<4sII', b'DRP1', len(header), len(payload))); f.write(header); f.write(payload)
print(len(out), 'tensors,', round((12 + len(header) + len(payload)) / 1e6, 2), 'MB')
