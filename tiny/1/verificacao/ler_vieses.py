# ler_vieses.py — fecha o certificado com valores do artefato
import struct
from ler_quantizacao import T, u32

PATH = r'E:\Sistemas de Verificação\Seminário\tiny\1\modelo_cardiaco_int8.tflite'
b = open(PATH, 'rb').read()
m = T(b, u32(b, 0))
bufs, sg = m.ts(4), m.ts(2)[0]
tens = sg.ts(0)

def data(i):
    v = bufs[tens[i].sc(2, u32, 0)].vec(0)
    if v is None: return b''
    st, n = v
    return b[st:st+n]

def ints(i, n, fmt):
    raw = data(i)
    return list(struct.unpack('<%d%s' % (n, fmt), raw[:n*(4 if fmt=='i' else 1)]))

CAMADAS = [
    ('camada 1', 9, 32*187, 8, 32, 187),
    ('camada 2', 7, 16*32,  6, 16,  32),
    ('saida',    5, 1*16,   4,  1,  16),
]
INT32MAX = 2147483647
print('%-9s %6s %6s %8s %14s %8s' % ('camada','max|w|','max|b|','termos','limite','%INT32MAX'))
for nome, wi, wn, bi, bn, termos in CAMADAS:
    W = ints(wi, wn, 'b')
    B = ints(bi, bn, 'i')
    mw, mb = max(abs(v) for v in W), max(abs(v) for v in B)
    lim = termos * mw * 255 + mb
    print('%-9s %6d %6d %8d %14d %7.3f%%' % (nome, mw, mb, termos, lim, 100*lim/INT32MAX))

print()
for nome, v in [('s_in', 0.030882352963089943), ('s_out', 0.00390625)]:
    print('%-6s float32 hex = 0x%s' % (nome, struct.pack('>f', v).hex()))
print('faixa entrada = [0, %.6f] mV' % (255*0.030882352963089943))