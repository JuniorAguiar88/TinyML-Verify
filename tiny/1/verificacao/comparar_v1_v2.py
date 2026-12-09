#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""comparar_v1_v2.py - avalia C1/C2/C3 por simulacao inteira antes de gravar.
Separa grampeamento baixo (ReLU) de grampeamento alto (saturacao real)."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
DELTA = 8.0
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1


def srdhm(a, b):
    if a == I32MIN and b == I32MIN:
        return I32MAX
    ab = a * b
    return (ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))) >> 31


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


def forward(xq, P):
    a = [int(v) for v in xq]
    st = []
    for L in P["camadas"]:
        ni, no, w, b = L["n_in"], L["n_out"], L["w"], L["b"]
        izp, ozp = L["in_zp"], L["out_zp"]
        lo, hi, mult, shift = L["act_min"], L["act_max"], L["mult"], L["shift"]
        xs = [v - izp for v in a]
        out, nlo, nhi, mx = [], 0, 0, 0
        for j in range(no):
            row = w[j * ni:(j + 1) * ni]
            acc = b[j] + sum(wi * xi for wi, xi in zip(row, xs))
            aa = -acc if acc < 0 else acc
            if aa > mx:
                mx = aa
            r = mbqm(acc, mult[j], shift[j]) + ozp
            if r < lo:
                nlo += 1; r = lo
            elif r > hi:
                nhi += 1; r = hi
            out.append(r)
        st.append({"n": no, "relu": nlo, "sat": nhi, "acc": mx})
        a = out
    return P["logistic"]["lut"][a[0] + 128], st


def main():
    P1 = json.load(open(BASE / "requant_params.json", encoding="utf-8"))
    P2 = json.load(open(BASE / "requant_params_v2.json", encoding="utf-8"))
    w = {k: np.array(v["data"], dtype=np.float32) for k, v in
         json.load(open(BASE / "pesos_float32.json", encoding="utf-8")).items()}

    def f32(xq):
        x = (np.asarray(xq, dtype=np.float32) - ZP_IN) * S_IN
        h1 = np.maximum(0, x @ w["dense_1/kernel"] + w["dense_1/bias"])
        h2 = np.maximum(0, h1 @ w["dense_2/kernel"] + w["dense_2/bias"])
        z = float((h2 @ w["output/kernel"] + w["output/bias"])[0])
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -88.0, 88.0))))

    def quant(v):
        q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
        return np.clip(q, -128, 127).astype(np.int8)

    X = np.load(RAIZ / "dataset" / "X_test.npy")
    y = np.load(RAIZ / "dataset" / "y_test.npy").astype(int)
    xs = json.load(open(BASE / "x_star_clinico.json", encoding="utf-8"))
    qmed = {r["indice"]: r["q_esp32"] for r in
            json.load(open(BASE / "holdout_resultado.json", encoding="utf-8"))["registros"]}

    casos = [(f"holdout[{i}]", [int(v) for v in quant(X[i])], int(y[i]))
             for i in range(len(X))]
    casos.append(("x* degrau 2mV", xs["x_int8"], None))
    casos.append(("all_rail", [127] * 187, None))
    pref = [f32(c[1]) for c in casos]

    print("=== CONFIRMACAO: intref v1 vs dispositivo ===")
    ok = 0
    for i in range(600):
        q, _ = forward(casos[i][1], P1)
        ok += (q == qmed[i])
    print(f"  {ok}/600 exatos\n")

    res = {}
    sat_agg = {}
    for tag, P in (("v1", P1), ("v2", P2)):
        rows, beats_sat, sat_ev = [], 0, [0, 0, 0]
        for i, (nome, xq, rot) in enumerate(casos):
            q, st = forward(xq, P)
            p = (q - ZP_OUT) * S_OUT
            d = abs(p - pref[i]) / S_OUT
            rows.append({"nome": nome, "q": q, "p": p, "d": d, "rot": rot,
                         "cls": int(q > 0), "p4": d <= DELTA,
                         "sat": [t["sat"] for t in st]})
            if i < 600:
                s = sum(t["sat"] for t in st)
                beats_sat += (s > 0)
                for k in range(3):
                    sat_ev[k] += st[k]["sat"]
        res[tag] = rows
        sat_agg[tag] = {"batimentos_com_saturacao": beats_sat, "eventos_por_camada": sat_ev}

    print("=== CRITERIOS DE ACEITACAO ===")
    for tag in ("v1", "v2"):
        h = res[tag][:600]
        ds = np.array([r["d"] for r in h])
        vio = sum(not r["p4"] for r in h)
        acc = sum(r["cls"] == r["rot"] for r in h)
        x_r, a_r = res[tag][600], res[tag][601]
        print(f"\n  {tag}:")
        print(f"    C1 x*       : delta {x_r['d']:7.3f} LSB  q={x_r['q']:4d}  "
              f"{'PASSA' if x_r['p4'] else 'FALHA'}")
        print(f"    C2 hold-out : media {ds.mean():.3f} | p95 {np.percentile(ds,95):.3f} "
              f"| max {ds.max():.3f} | violacoes {vio}/600  "
              f"{'PASSA' if vio == 0 else 'FALHA'}")
        print(f"    C3 acuracia : {acc}/600 ({100*acc/600:.2f}%)  "
              f"{'PASSA' if acc >= 465 else 'FALHA'}")
        print(f"    all_rail    : delta {a_r['d']:7.3f} LSB  q={a_r['q']:4d}  "
              f"{'PASSA' if a_r['p4'] else 'FALHA'}")
        print(f"    saturacao no hold-out: {sat_agg[tag]['batimentos_com_saturacao']}/600 "
              f"batimentos, eventos por camada {sat_agg[tag]['eventos_por_camada']}")

    d1 = np.array([r["d"] for r in res["v1"][:600]])
    d2 = np.array([r["d"] for r in res["v2"][:600]])
    piorou = int((d2 > d1).sum())
    print(f"\n=== REGRESSAO NO HOLD-OUT ===")
    print(f"  amostras que pioraram: {piorou}/600 | melhoraram: {int((d2 < d1).sum())}/600")
    print(f"  maior aumento: {float((d2-d1).max()):.3f} LSB | "
          f"razao de maximos: {d2.max()/d1.max():.3f}")

    print("\n=== TRACO: relu (grampo baixo) vs sat (grampo alto) ===")
    for nome, xq in (("x*", xs["x_int8"]), ("holdout[261]", casos[261][1]),
                     ("holdout[275]", casos[275][1]), ("all_rail", [127]*187)):
        for tag, P in (("v1", P1), ("v2", P2)):
            q, st = forward(xq, P)
            s = " | ".join(f"L{k+1} n={t['n']:2d} relu={t['relu']:2d} "
                           f"sat={t['sat']:2d} acc={t['acc']:7d}"
                           for k, t in enumerate(st))
            print(f"  {nome:13s} {tag}: q={q:4d}  {s}")

    json.dump({"criterios": {t: {"x_star": res[t][600], "all_rail": res[t][601],
                                 "holdout_max": max(r["d"] for r in res[t][:600]),
                                 "holdout_violacoes": sum(not r["p4"] for r in res[t][:600]),
                                 "acuracia": sum(r["cls"] == r["rot"] for r in res[t][:600]),
                                 "saturacao": sat_agg[t]} for t in ("v1", "v2")},
               "registros": res},
              open(BASE / "comparacao_v1_v2.json", "w", encoding="utf-8"), indent=2)
    print(f"\nArtefato: {BASE / 'comparacao_v1_v2.json'}")


if __name__ == "__main__":
    main()