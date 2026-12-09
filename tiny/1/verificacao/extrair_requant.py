#!/usr/bin/env python3
"""extrair_requant.py - le pesos e parametros de requantizacao do .tflite."""
import struct, json, math
from pathlib import Path

BASE = Path(__file__).resolve().parent
import sys
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE.parent / "modelo_cardiaco_int8.tflite"
BUILTIN = {9:"FULLY_CONNECTED",14:"LOGISTIC",22:"RESHAPE",45:"STRIDED_SLICE",77:"SHAPE",83:"PACK"}
DT = {0:"float32",2:"int32",3:"uint8",4:"int64",7:"int16",9:"int8"}

class FB:
    def __init__(s, b): s.b = b
    def u8(s,p): return s.b[p]
    def u16(s,p): return struct.unpack_from('<H',s.b,p)[0]
    def i32(s,p): return struct.unpack_from('<i',s.b,p)[0]
    def u32(s,p): return struct.unpack_from('<I',s.b,p)[0]
    def f32(s,p): return struct.unpack_from('<f',s.b,p)[0]
    def tbl(s,p): return (p, p - s.i32(p))
    def fld(s,t,fid):
        pos,vt = t
        if 4+2*fid >= s.u16(vt): return None
        o = s.u16(vt+4+2*fid)
        return pos+o if o else None
    def sub(s,t,fid):
        f = s.fld(t,fid)
        return s.tbl(f + s.u32(f)) if f is not None else None
    def vec(s,t,fid):
        f = s.fld(t,fid)
        if f is None: return None
        v = f + s.u32(f); return (v, s.u32(v))
    def vt(s,v,i,sz=4):
        base,_ = v; return base+4+i*sz
    def vtbl(s,v,i):
        e = s.vt(v,i); return s.tbl(e + s.u32(e))
    def vi32(s,v,i): return s.i32(s.vt(v,i))
    def vf32(s,v,i): return s.f32(s.vt(v,i))
    def vi64(s,v,i): return struct.unpack_from('<q',s.b,s.vt(v,i,8))[0]
    def string(s,t,fid):
        f = s.fld(t,fid)
        if f is None: return None
        p = f + s.u32(f); n = s.u32(p)
        return s.b[p+4:p+4+n].decode('utf-8','replace')
    def scal(s,t,fid,fn,d=0):
        f = s.fld(t,fid)
        return getattr(s,fn)(f) if f is not None else d

def qmult(m):
    if m == 0.0: return 0, 0
    q, ex = math.frexp(m)
    qf = int(round(q * (1 << 31)))
    if qf == (1 << 31): qf //= 2; ex += 1
    if ex < -31: return 0, 0
    return qf, ex

def main():
    fb = FB(SRC.read_bytes())
    root = fb.tbl(fb.u32(0))
    codes = fb.vec(root,1); sgs = fb.vec(root,2); bufs = fb.vec(root,4)
    sg = fb.vtbl(sgs,0)
    tv = fb.vec(sg,0); ov = fb.vec(sg,3)

    tensores = []
    for i in range(tv[1]):
        t = fb.vtbl(tv,i)
        shp = fb.vec(t,0)
        shape = [fb.vi32(shp,j) for j in range(shp[1])] if shp else []
        q = fb.sub(t,4)
        sc = zp = []
        if q is not None:
            sv = fb.vec(q,2); zv = fb.vec(q,3)
            sc = [fb.vf32(sv,j) for j in range(sv[1])] if sv else []
            zp = [fb.vi64(zv,j) for j in range(zv[1])] if zv else []
        tensores.append({"idx":i,"nome":fb.string(t,3),"shape":shape,
                         "dtype":DT.get(fb.scal(t,1,'u8'),str(fb.scal(t,1,'u8'))),
                         "buffer":fb.scal(t,2,'u32'),"scale":sc,"zero_point":zp,
                         "qdim":fb.scal(q,6,'i32') if q is not None else 0})

    def dados(bi):
        b = fb.vtbl(bufs,bi); dv = fb.vec(b,0)
        if dv is None: return b""
        base,n = dv; return fb.b[base+4:base+4+n]

    ops = []
    for i in range(ov[1]):
        o = fb.vtbl(ov,i)
        ci = fb.scal(o,0,'u32'); c = fb.vtbl(codes,ci)
        bc = fb.scal(c,3,'i32', fb.scal(c,0,'u8'))
        iv = fb.vec(o,1); outv = fb.vec(o,2)
        bo = fb.sub(o,4)
        ops.append({"op":i,"code":BUILTIN.get(bc,bc),
                    "in":[fb.vi32(iv,j) for j in range(iv[1])] if iv else [],
                    "out":[fb.vi32(outv,j) for j in range(outv[1])] if outv else [],
                    "fused":fb.scal(bo,0,'u8') if bo is not None else 0})

    print("=== TENSORES ===")
    for t in tensores:
        print(f"  [{t['idx']:2d}] {t['dtype']:<8} {str(t['shape']):<14} "
              f"nsc={len(t['scale'])} zp={t['zero_point'][:2]} {t['nome'][:52]}")
    print("\n=== OPERADORES ===")
    for o in ops:
        print(f"  {o['op']}: {o['code']:<16} in={o['in']} out={o['out']} fused={o['fused']}")

    camadas = []
    for o in ops:
        if o["code"] != "FULLY_CONNECTED": continue
        ti, tf, tb = o["in"][0], o["in"][1], o["in"][2]
        to = o["out"][0]
        T = tensores
        raw_w = dados(T[tf]["buffer"]); raw_b = dados(T[tb]["buffer"])
        n_out, n_in = T[tf]["shape"]
        w = list(struct.unpack(f'<{n_out*n_in}b', raw_w))
        b = list(struct.unpack(f'<{n_out}i', raw_b))
        s_in = T[ti]["scale"][0]; s_out = T[to]["scale"][0]
        mult, shift = [], []
        for j in range(n_out):
            s_w = T[tf]["scale"][j if len(T[tf]["scale"])>1 else 0]
            m, sh = qmult(s_in * s_w / s_out)
            mult.append(m); shift.append(sh)
        zp_out = T[to]["zero_point"][0]
        amin = max(-128, zp_out) if o["fused"] == 1 else -128
        camadas.append({"nome":T[to]["nome"],"in":ti,"filter":tf,"bias":tb,"out":to,
                        "n_in":n_in,"n_out":n_out,"w":w,"b":b,
                        "mult":mult,"shift":shift,
                        "in_zp":T[ti]["zero_point"][0],"out_zp":zp_out,
                        "act_min":amin,"act_max":127,"fused":o["fused"],
                        "s_in":s_in,"s_out":s_out})
        print(f"\n=== CAMADA {T[to]['nome'][:40]} ===")
        print(f"  {n_in} -> {n_out}  in_zp={T[ti]['zero_point'][0]} out_zp={zp_out} "
              f"clamp=[{amin},127] fused={o['fused']}")
        print(f"  mult[0:3]={mult[:3]} shift[0:3]={shift[:3]}  per_channel={len(T[tf]['scale'])>1}")

    log = next((o for o in ops if o["code"]=="LOGISTIC"), None)
    logistic = None
    if log:
        ti, to = log["in"][0], log["out"][0]
        si, zi = tensores[ti]["scale"][0], tensores[ti]["zero_point"][0]
        so, zo = tensores[to]["scale"][0], tensores[to]["zero_point"][0]
        lut = []
        for i in range(256):
            real = (i - 128 - zi) * si
            val = 1.0/(1.0+math.exp(-max(-88.0,min(88.0,real))))
            lut.append(max(-128,min(127,int(round(val/so))+zo)))
        logistic = {"in":ti,"out":to,"s_in":si,"in_zp":zi,"s_out":so,"out_zp":zo,"lut":lut}
        print(f"\n=== LOGISTIC === in_zp={zi} out_zp={zo} s_out={so}")
        print(f"  lut[0]={lut[0]} lut[128]={lut[128]} lut[255]={lut[255]}")

    gi = fb.vec(sg,1); go = fb.vec(sg,2)
    saida = {"graph_input":fb.vi32(gi,0),"graph_output":fb.vi32(go,0),
             "tensores":tensores,"ops":ops,"camadas":camadas,"logistic":logistic}
    nome_saida = "requant_params_v2.json" if len(sys.argv) > 1 else "requant_params.json"
    with open(BASE/nome_saida,"w",encoding="utf-8") as f:
        json.dump(saida,f,indent=2)
    print(f"\nSalvo em {BASE/'requant_params.json'}")

if __name__ == "__main__":
    main()