#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""discriminar_semantica.py - testa variantes de arredondamento em v1 (719) e v2 (602)."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1
M31 = 1 << 31

P1 = json.load(open(BASE / "requant_params.json", encoding="utf-8"))
P2 = json.load(open(BASE / "requant_params_v2.json", encoding="utf-8"))


def quant(v):
    q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    return [int(t) for t in np.clip(q, -128, 127)]


def casos_v1():
    C = []
    X = np.load(RAIZ / "dataset" / "X_test.npy")
    for r in json.load(open(BASE / "holdout_resultado.json", encoding="utf-8"))["registros"]:
        C.append((f"h[{r['indice']}]", quant(X[r["indice"]]), r["q_esp32"]))
    f = BASE / "caracterizacao_p4.json"
    if f.exists():
        for k, r in enumerate(json.load(open(f, encoding="utf-8"))["results"]):
            x = r.get("x_int8", r.get("x_raw"))
            C.append((f"sin[{k}]", [int(v) for v in x], r["q_esp32"]))
    for nome, tag in (("ood_fisiologico.json", "v1ood"), ("ood_v2_resultado.json", "v2ood")):
        f = BASE / nome
        if f.exists():
            for k, r in enumerate(json.load(open(f, encoding="utf-8"))):
                if r.get("ok"):
                    C.append((f"{tag}[{k}]", r["x_int8"], r["q_esp32"]))
    return C


def casos_v2():
    R = json.load(open(BASE / "holdout_v2_resultado.json", encoding="utf-8"))["registros"]
    X = np.load(RAIZ / "dataset" / "X_test.npy")
    xs = json.load(open(BASE / "x_star_clinico.json", encoding="utf-8"))
    C = []
    for i, r in enumerate(R):
        xq = quant(X[i]) if i < 600 else (xs["x_int8"] if i == 600 else [127] * 187)
        C.append((r["nome"], xq, r["q"]))
    return C


def mk(sm, pm):
    def srdhm(a, b):
        if a == I32MIN and b == I32MIN:
            return I32MAX
        n = a * b + ((1 << 30) if a * b >= 0 else 1 - (1 << 30))
        if sm == "floor":
            return n >> 31
        q = abs(n) // M31
        return q if n >= 0 else -q

    def pot(x, e):
        if e == 0:
            return x
        if pm == "halfup":
            return (x + (1 << (e - 1))) >> e
        mask = (1 << e) - 1
        rem = x & mask
        base = mask >> 1
        if pm == "std":
            thr = base + (1 if x < 0 else 0)
            return (x >> e) + (1 if rem > thr else 0)
        if pm == "sem_mais1":
            return (x >> e) + (1 if rem > base else 0)
        thr = base + (1 if x < 0 else 0)
        return (x >> e) + (1 if rem >= thr else 0)

    def fwd(xq, P):
        a = list(xq)
        for L in P["camadas"]:
            ni, no, w, b = L["n_in"], L["n_out"], L["w"], L["b"]
            xs_ = [v - L["in_zp"] for v in a]
            out = []
            for j in range(no):
                row = w[j * ni:(j + 1) * ni]
                acc = b[j] + sum(wi * xi for wi, xi in zip(row, xs_))
                s = L["shift"][j]
                hi = srdhm(acc * (1 << (s if s > 0 else 0)), L["mult"][j])
                r = pot(hi, -s if s < 0 else 0) + L["out_zp"]
                out.append(max(L["act_min"], min(L["act_max"], r)))
            a = out
        return P["logistic"]["lut"][a[0] + 128]
    return fwd


C1, C2 = casos_v1(), casos_v2()
print(f"casos v1: {len(C1)} | casos v2: {len(C2)} | total {len(C1)+len(C2)}\n")
print(f"{'srdhm':7s} {'pot':11s} {'v1':>9s} {'v2':>9s} {'total':>11s}")
res = []
for sm in ("floor", "trunc"):
    for pm in ("std", "sem_mais1", "ge", "halfup"):
        f = mk(sm, pm)
        a = sum(f(x, P1) == q for _, x, q in C1)
        b = sum(f(x, P2) == q for _, x, q in C2)
        t = a + b
        res.append((sm, pm, a, b, t))
        marca = "  <== TODOS" if t == len(C1) + len(C2) else ""
        print(f"{sm:7s} {pm:11s} {a:4d}/{len(C1):<4d} {b:4d}/{len(C2):<4d} "
              f"{t:5d}/{len(C1)+len(C2):<5d}{marca}")

lut = P2["logistic"]["lut"]
print(f"\nLUT v2 em torno do empate: idx81={lut[81]} idx82={lut[82]} "
      f"(salto de {lut[82]-lut[81]} codigos)")
json.dump([{"srdhm": s, "pot": p, "v1": a, "v2": b, "total": t} for s, p, a, b, t in res],
          open(BASE / "semantica_arredondamento.json", "w", encoding="utf-8"), indent=2)
print(f"\nArtefato: {BASE/'semantica_arredondamento.json'}")