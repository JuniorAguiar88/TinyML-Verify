# ler_quantizacao.py — leitura do .tflite sem TensorFlow, sem numpy, sem DLL
# Usa apenas struct (builtin), sys, os. Hash é opcional.
import struct, sys, os

# ---------- leitores FlatBuffer ----------
def u8(b,p):  return b[p]
def u16(b,p): return struct.unpack_from('<H',b,p)[0]
def i32(b,p): return struct.unpack_from('<i',b,p)[0]
def u32(b,p): return struct.unpack_from('<I',b,p)[0]
def f32(b,p): return struct.unpack_from('<f',b,p)[0]
def i64(b,p): return struct.unpack_from('<q',b,p)[0]

class T:
    def __init__(self, b, pos):
        self.b, self.pos = b, pos
        self.vt = pos - i32(b, pos)
        self.vtsz = u16(b, self.vt)
    def off(self, f):
        i = 4 + 2*f
        return u16(self.b, self.vt + i) if i < self.vtsz else 0
    def fp(self, f):
        o = self.off(f)
        return self.pos + o if o else None
    def sc(self, f, rd, d=None):
        p = self.fp(f)
        return rd(self.b, p) if p is not None else d
    def vec(self, f):
        p = self.fp(f)
        if p is None: return None
        vp = p + u32(self.b, p)
        return (vp + 4, u32(self.b, vp))
    def s(self, f):
        v = self.vec(f)
        if v is None: return None
        st, n = v
        return self.b[st:st+n].decode('utf-8','replace')
    def t(self, f):
        p = self.fp(f)
        return T(self.b, p + u32(self.b, p)) if p is not None else None
    def ts(self, f):
        v = self.vec(f)
        if v is None: return []
        st, n = v
        out = []
        for i in range(n):
            ep = st + 4*i
            out.append(T(self.b, ep + u32(self.b, ep)))
        return out
    def iv(self, f):
        v = self.vec(f)
        if v is None: return []
        st, n = v
        return [i32(self.b, st+4*i) for i in range(n)]
    def fv(self, f):
        v = self.vec(f)
        if v is None: return []
        st, n = v
        return [f32(self.b, st+4*i) for i in range(n)]
    def lv(self, f):
        v = self.vec(f)
        if v is None: return []
        st, n = v
        return [i64(self.b, st+8*i) for i in range(n)]

TT = {0:'FLOAT32',1:'FLOAT16',2:'INT32',3:'UINT8',4:'INT64',5:'STRING',
      6:'BOOL',7:'INT16',8:'COMPLEX64',9:'INT8',10:'FLOAT64',
      11:'COMPLEX128',12:'UINT64',15:'UINT32',16:'UINT16',17:'INT4'}

def parse(path):
    b = open(path,'rb').read()
    m = T(b, u32(b,0))
    sgs = m.ts(2)
    if not sgs: raise ValueError('sem subgrafo')
    sg = sgs[0]
    ins, outs = sg.iv(1), sg.iv(2)
    tensors = []
    for idx, t in enumerate(sg.ts(0)):
        q = t.t(4)
        tensors.append(dict(
            idx=idx, name=t.s(3) or '(sem nome)',
            shape=t.iv(0), dtype=TT.get(t.sc(1,u8,0), str(t.sc(1,u8,0))),
            buffer=t.sc(2,u32,0),
            scale=q.fv(2) if q else [], zero_point=q.lv(3) if q else [],
            qdim=q.sc(6,i32,0) if q else 0))
    return dict(version=m.sc(0,u32), size=len(b),
                inputs=ins, outputs=outs, tensors=tensors, name=sg.s(4))

def sha(path):
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path,'rb') as f:
            for c in iter(lambda: f.read(1<<20), b''): h.update(c)
        return h.hexdigest()
    except Exception as e:
        return 'indisponivel (%s)' % type(e).__name__

def show(path):
    d = parse(path)
    print('='*72)
    print('arquivo   :', path)
    print('bytes     :', d['size'], '(artigo registra 11.328)')
    print('sha256    :', sha(path))
    print('versao    :', d['version'], '| subgrafo:', d['name'])
    print('tensores  :', len(d['tensors']))
    print('-'*72)
    print('%-3s %-46s %-12s %-9s' % ('#','nome','shape','dtype'))
    for t in d['tensors']:
        mark = ''
        if t['idx'] in d['inputs']:  mark = ' <- ENTRADA'
        if t['idx'] in d['outputs']: mark = ' <- SAIDA'
        print('%-3d %-46s %-12s %-9s%s' % (
            t['idx'], t['name'][:46], str(t['shape']), t['dtype'], mark))
    print('-'*72)
    print('QUANTIZACAO')
    for t in d['tensors']:
        if not t['scale'] and not t['zero_point']: continue
        sc, zp = t['scale'], t['zero_point']
        print('  [%d] %s' % (t['idx'], t['name']))
        print('      shape=%s dtype=%s qdim=%d' % (t['shape'], t['dtype'], t['qdim']))
        print('      scale      = %s' % ([repr(x) for x in sc] if len(sc)<5 else '%d valores, primeiro %r' % (len(sc), sc[0])))
        print('      zero_point = %s' % (zp if len(zp)<5 else '%d valores, primeiro %d' % (len(zp), zp[0])))
    print('-'*72)
    print('CONTRATO DE ENTRADA E SAIDA')
    for label, ids in (('ENTRADA', d['inputs']), ('SAIDA', d['outputs'])):
        for i in ids:
            t = d['tensors'][i]
            s = t['scale'][0] if t['scale'] else None
            z = t['zero_point'][0] if t['zero_point'] else None
            print('  %s  tensor %d  %s  shape=%s' % (label, i, t['dtype'], t['shape']))
            print('      scale      = %r' % s)
            print('      zero_point = %r' % z)
    print('-'*72)
    amb = [t for t in d['tensors'] if t['shape']==[1] and t['dtype']=='INT32']
    print('tensores [1] INT32 (ambiguos por forma+tipo): %d' % len(amb))
    for t in amb: print('   [%d] %s' % (t['idx'], t['name']))
    print('='*72)

if __name__ == '__main__':
    args = sys.argv[1:]
    if args:
        for p in args: show(p)
    else:
        raiz = r'E:\Sistemas de Verificação'
        achados = []
        for dp, dn, fn in os.walk(raiz):
            dn[:] = [x for x in dn if x not in ('.git','.pio','node_modules','__pycache__')]
            for f in fn:
                if f.lower().endswith('.tflite'):
                    achados.append(os.path.join(dp,f))
        if not achados:
            print('nenhum .tflite encontrado em', raiz)
            print('passe o caminho: py -3.13 ler_quantizacao.py "C:\\...\\modelo.tflite"')
        else:
            print('encontrados %d arquivo(s) .tflite\n' % len(achados))
            for p in achados:
                try: show(p)
                except Exception as e: print('ERRO em', p, ':', e)