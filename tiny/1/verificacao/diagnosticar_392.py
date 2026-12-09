#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnosticar_392.py - localiza a divergencia dispositivo vs intref no v2."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1
M31 = 1 << 31

P = json.load(open(BASE / "requant_params_v2.json", encoding="utf-8"))
R = json.load(open(BASE / "holdout_v2_resultado.json", encoding="utf-8"))["registros"]
X = np.load(RAIZ / "dataset" / "X_test.npy")
xs = json.load(open(BASE / "x_star_clinico.json", encoding="utf-8"))


def quant(v):
    q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    return [int(t) for t in np.clip(q, -128, 127)]


casos = [(r["nome"], quant(X[i]) if i < 600 else
          (xs["x_int8"] if i == 600 else [127] * 187), r["q"])
         for i, r in enumerate(R)]


def mk(srdhm_mode, pot_mode):
    def srdhm(a, b):
        if a == I32MIN and b == I32MIN:
            return I32MAX
        ab = a * b
        n = ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))
        if srdhm_mode == "floor":
            return n >> 31
        q = abs(n) // M31
        return q if n >= 0 else -q

    def rdbypot(x, e):
        if e == 0:
            return x
        mask = (1 << e) - 1
        rem = x & mask
        base = mask >> 1
        if pot_mode == "std":
            thr = base + (1 if x < 0 else 0)
            return (x >> e) + (1 if rem > thr else 0)
        if pot_mode == "sem_mais1":
            return (x >> e) + (1 if rem > base else 0)
        thr = base + (1 if x < 0 else 0)
        return (x >> e) + (1 if rem >= thr else 0)

    def fwd(xq, trace=False):
        a = list(xq)
        tr = []
        for L in P["camadas"]:
            ni, no, w, b = L["n_in"], L["n_out"], L["w"], L["b"]
            xs_ = [v - L["in_zp"] for v in a]
            out, ties = [], []
            for j in range(no):
                row = w[j * ni:(j + 1) * ni]
                acc = b[j] + sum(wi * xi for wi, xi in zip(row, xs_))
                m, s = L["mult"][j], L["shift"][j]
                left = s if s > 0 else 0
                right = -s if s < 0 else 0
                prod = acc * (1 << left) * m
                n = prod + ((1 << 30) if prod >= 0 else 1 - (1 << 30))
                hi = srdhm(acc * (1 << left), m)
                if n % M31 == 0:
                    ties.append(("srdhm", j, acc))
                if right:
                    mask = (1 << right) - 1
                    if (hi & mask) == (mask >> 1) + (1 if hi < 0 else 0):
                        ties.append(("pot", j, hi))
                r = rdbypot(hi, right) + L["out_zp"]
                out.append(max(L["act_min"], min(L["act_max"], r)))
            tr.append(ties)
            a = out
        q = P["logistic"]["lut"][a[0] + 128]
        return (q, tr) if trace else q
    return fwd


print("=== REGISTRO DO DIVERGENTE ===")
for r in R:
    if not r["bate_intref"]:
        print(f"  {r['nome']}  dispositivo q={r['q']}  intref q={r['intref']}  "
              f"dif={r['q']-r['intref']:+d}  p_f32={r['p_f32_rede']:.6f}  "
              f"d_rede={r['d_rede']:.3f}")

alvo = next(i for i, r in enumerate(R) if not r["bate_intref"])
nome, xq, qdev = casos[alvo]
print(f"\n=== EMPATES NO TRACO DE {nome} (baseline) ===")
base = mk("floor", "std")
qb, tr = base(xq, trace=True)
for k, t in enumerate(tr):
    print(f"  camada {k+1}: {len(t)} empates  {t[:6]}")
print(f"  baseline q={qb}  dispositivo q={qdev}")

print("\n=== VARREDURA DE SEMANTICAS ===")
bons = []
for sm in ("floor", "trunc"):
    for pm in ("std", "sem_mais1", "ge"):
        f = mk(sm, pm)
        q = f(xq)
        marca = "BATE" if q == qdev else "nao"
        print(f"  srdhm={sm:6s} pot={pm:10s} -> q={q:4d}  {marca}")
        if q == qdev:
            bons.append((sm, pm, f))

print("\n=== VALIDACAO DAS VARIANTES QUE BATEM EM 602 CASOS ===")
for sm, pm, f in bons:
    ok = sum(f(c[1]) == c[2] for c in casos)
    print(f"  srdhm={sm:6s} pot={pm:10s} -> {ok}/602")
    if ok == 602:
        print("    ^ esta semantica reproduz o dispositivo em todos os casos")