#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""validar_intref.py - forward inteiro fiel ao TFLite Micro, validado contra o dispositivo."""
import json, math
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1


def srdhm(a, b):
    if a == I32MIN and b == I32MIN:
        return I32MAX
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else 1 - (1 << 30)
    return (ab + nudge) >> 31


def rdbypot(x, e):
    if e == 0:
        return x
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)


def mbqm(x, m, s):
    left = s if s > 0 else 0
    right = -s if s < 0 else 0
    return rdbypot(srdhm(x * (1 << left), m), right)


def forward_int(xq, P, trace=False):
    a = [int(v) for v in xq]
    tr = []
    for L in P["camadas"]:
        ni, no = L["n_in"], L["n_out"]
        w, b = L["w"], L["b"]
        xs = [v - L["in_zp"] for v in a]
        out, nclip, accs = [], 0, []
        for j in range(no):
            row = w[j * ni:(j + 1) * ni]
            acc = b[j] + sum(wi * xi for wi, xi in zip(row, xs))
            accs.append(acc)
            r = mbqm(acc, L["mult"][j], L["shift"][j]) + L["out_zp"]
            c = max(L["act_min"], min(L["act_max"], r))
            if c != r:
                nclip += 1
            out.append(c)
        tr.append({"nome": L["nome"][:38], "n": no, "clip": nclip,
                   "acc_max_abs": max(abs(v) for v in accs),
                   "act_min": min(out), "act_max": max(out)})
        a = out
    q = P["logistic"]["lut"][a[0] + 128]
    return (q, a[0], tr) if trace else q


def pesos_f32(p):
    d = json.load(open(p, encoding="utf-8"))
    return {k: np.array(v["data"], dtype=np.float32) for k, v in d.items()}


def forward_f32(x_mV, w):
    x = np.asarray(x_mV, dtype=np.float32)
    h1 = np.maximum(0, x @ w["dense_1/kernel"] + w["dense_1/bias"])
    h2 = np.maximum(0, h1 @ w["dense_2/kernel"] + w["dense_2/bias"])
    z = float((h2 @ w["output/kernel"] + w["output/bias"])[0])
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -88.0, 88.0))))


def deq(xq):
    return (np.asarray(xq, dtype=np.float32) - ZP_IN) * S_IN


def quant_mv(v):
    q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    return np.clip(q, -128, 127).astype(np.int8)


def coletar(P):
    """Reconstroi os 719 vetores ja medidos: (origem, x_int8, q_medido)."""
    V = []
    X = np.load(RAIZ / "dataset" / "X_test.npy")
    f = BASE / "holdout_resultado.json"
    if f.exists():
        for r in json.load(open(f, encoding="utf-8"))["registros"]:
            V.append(("holdout", [int(v) for v in quant_mv(X[r["indice"]])], r["q_esp32"]))
    f = BASE / "caracterizacao_p4.json"
    if f.exists():
        for r in json.load(open(f, encoding="utf-8"))["results"]:
            x = r.get("x_int8", r.get("x_raw"))
            V.append(("sintetico", [int(v) for v in x], r["q_esp32"]))
    for nome, tag in (("ood_fisiologico.json", "ood_v1"), ("ood_v2_resultado.json", "ood_v2")):
        f = BASE / nome
        if f.exists():
            for r in json.load(open(f, encoding="utf-8")):
                if r.get("ok"):
                    V.append((tag, r["x_int8"], r["q_esp32"]))
    return V


def main():
    P = json.load(open(BASE / "requant_params.json", encoding="utf-8"))
    w = pesos_f32(BASE / "pesos_float32.json")

    print("=== INTEGRIDADE DOS PARAMETROS ===")
    for L in P["camadas"]:
        ti = P["tensores"][L["in"]]
        tf = P["tensores"][L["filter"]]
        tb = P["tensores"][L["bias"]]
        errs = []
        for j in range(L["n_out"]):
            sw = tf["scale"][j if len(tf["scale"]) > 1 else 0]
            esperado = ti["scale"][0] * sw
            obtido = tb["scale"][j if len(tb["scale"]) > 1 else 0]
            if esperado > 0 and abs(obtido / esperado - 1) > 1e-4:
                errs.append(j)
        print(f"  {L['nome'][:36]:<36} bias_scale == s_in*s_w: "
              f"{'OK' if not errs else f'DIVERGE em {len(errs)} canais'}")

    lut = P["logistic"]["lut"]
    print(f"\n=== ALCANCE DA SAIDA (P2) ===")
    print(f"  LUT: min {min(lut)} max {max(lut)} | codigos distintos {len(set(lut))}")
    print(f"  p_min {(min(lut)-ZP_OUT)*S_OUT:.6f}  p_max {(max(lut)-ZP_OUT)*S_OUT:.6f}")

    V = coletar(P)
    print(f"\n=== VALIDACAO CONTRA O DISPOSITIVO ({len(V)} vetores) ===")
    ok, bad = 0, []
    por_origem = {}
    for origem, xq, qmed in V:
        qi = forward_int(xq, P)
        d = por_origem.setdefault(origem, [0, 0])
        d[1] += 1
        if qi == qmed:
            ok += 1
            d[0] += 1
        else:
            bad.append((origem, qi, qmed, xq))
    for k, (a, b) in sorted(por_origem.items()):
        print(f"  {k:<10} {a}/{b} exatos")
    print(f"  TOTAL      {ok}/{len(V)} exatos")
    if bad:
        print(f"\n  primeiros 10 divergentes (intref vs dispositivo):")
        for o, qi, qm, _ in bad[:10]:
            print(f"    {o:<10} intref {qi:5d}  dispositivo {qm:5d}  dif {qi-qm:+d}")

    print("\n=== TRACO DO CONTRAEXEMPLO CLINICO x* ===")
    xs = json.load(open(BASE / "x_star_clinico.json", encoding="utf-8"))
    qi, logit, tr = forward_int(xs["x_int8"], P, trace=True)
    pf = forward_f32(deq(xs["x_int8"]), w)
    print(f"  intref q = {qi} | dispositivo q = {xs['q_esp32']} | logit q = {logit} (zp -33)")
    print(f"  referencia float32 = {pf:.6f} | intref p = {(qi-ZP_OUT)*S_OUT:.6f}")
    print(f"  delta_rede intref = {abs((qi-ZP_OUT)*S_OUT - pf)/S_OUT:.3f} LSB "
          f"| medido = {xs['delta_rede_lsb']:.3f} LSB")
    for t in tr:
        print(f"  {t['nome']:<38} n={t['n']:2d} clip={t['clip']:2d} "
              f"max|acc|={t['acc_max_abs']:9d} act=[{t['act_min']},{t['act_max']}]")

    json.dump({"total": len(V), "exatos": ok,
               "por_origem": {k: {"exatos": a, "total": b} for k, (a, b) in por_origem.items()},
               "divergentes": [{"origem": o, "intref": qi, "dispositivo": qm}
                               for o, qi, qm, _ in bad],
               "lut_min": min(lut), "lut_max": max(lut)},
              open(BASE / "intref_validacao.json", "w", encoding="utf-8"), indent=2)
    print(f"\nArtefato: {BASE / 'intref_validacao.json'}")


if __name__ == "__main__":
    main()