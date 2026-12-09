#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""medir_v2.py - re-medicao no ESP32 com o artefato v2 (CEGIS iteracao 1)."""
import json, time
from pathlib import Path
import numpy as np
import serial

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
DELTA = 8.0
PORT, BAUD, TIMEOUT = "COM8", 115200, 5.0
MODELO_ESPERADO = 11408
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1


def srdhm(a, b):
    if a == I32MIN and b == I32MIN: return I32MAX
    ab = a * b
    return (ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))) >> 31


def rdbypot(x, e):
    if e == 0: return x
    mask = (1 << e) - 1
    rem = x & mask
    return (x >> e) + (1 if rem > ((mask >> 1) + (1 if x < 0 else 0)) else 0)


def mbqm(x, m, s):
    return rdbypot(srdhm(x * (1 << (s if s > 0 else 0)), m), -s if s < 0 else 0)


def intref(xq, P):
    a = [int(v) for v in xq]
    for L in P["camadas"]:
        ni, no, w, b = L["n_in"], L["n_out"], L["w"], L["b"]
        xs = [v - L["in_zp"] for v in a]
        out = []
        for j in range(no):
            row = w[j * ni:(j + 1) * ni]
            acc = b[j] + sum(wi * xi for wi, xi in zip(row, xs))
            r = mbqm(acc, L["mult"][j], L["shift"][j]) + L["out_zp"]
            out.append(max(L["act_min"], min(L["act_max"], r)))
        a = out
    return P["logistic"]["lut"][a[0] + 128]


def aguardar_ready(ser, timeout=25):
    print("Aguardando firmware... (aperte o botao EN do ESP32 agora)")
    fim, buf = time.time() + timeout, b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            txt = buf.decode(errors="replace")
            if "READY" in txt:
                for ln in txt.split("\n"):
                    if "READY" in ln:
                        ln = ln.strip()
                        print(f"  {ln}")
                        if f"model={MODELO_ESPERADO}" not in ln:
                            print(f"\nABORTA: esperado model={MODELO_ESPERADO}. "
                                  "O cabecalho v2 nao foi vinculado.")
                            return False
                if ser.in_waiting: ser.read(ser.in_waiting)
                return True
        time.sleep(0.05)
    print("Timeout aguardando READY.")
    return False


def enviar(ser, xq, tent=2):
    pay = b"V" + bytes(int(v) & 0xFF for v in xq)
    for _ in range(tent + 1):
        ser.reset_input_buffer(); ser.write(pay); ser.flush()
        fim, buf = time.time() + TIMEOUT, b""
        while time.time() < fim:
            if ser.in_waiting:
                buf += ser.read(ser.in_waiting)
                while b"\n" in buf:
                    ln, buf = buf.split(b"\n", 1)
                    s = ln.decode(errors="replace").strip()
                    if s.startswith("q:") and " us:" in s:
                        try:
                            a, b = s.split()[:2]
                            return int(a[2:]), int(b[3:])
                        except Exception:
                            pass
            else:
                time.sleep(0.001)
    return None, None


def main():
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
    sim = json.load(open(BASE / "comparacao_v1_v2.json", encoding="utf-8"))["registros"]["v2"]

    casos = [(f"holdout[{i}]", [int(v) for v in quant(X[i])], int(y[i]))
             for i in range(len(X))]
    casos.append(("x* degrau 2mV", xs["x_int8"], None))
    casos.append(("all_rail", [127] * 187, None))

    try:
        ser = serial.Serial(PORT, BAUD, timeout=TIMEOUT)
    except serial.SerialException as e:
        print(f"Nao abriu {PORT}: {e}. Feche o monitor serial."); return
    time.sleep(1.0)
    if not aguardar_ready(ser):
        ser.close(); return

    print(f"\nInjetando {len(casos)} vetores...")
    regs, falhas = [], []
    for i, (nome, xq, rot) in enumerate(casos):
        q, us = enviar(ser, xq)
        if q is None:
            falhas.append(nome); continue
        p = (q - ZP_OUT) * S_OUT
        pr = f32(xq)
        qi = intref(xq, P2)
        regs.append({"nome": nome, "rot": rot, "q": q, "p": p, "p_f32_rede": pr,
                     "d_rede": abs(p - pr) / S_OUT, "us": us,
                     "cls": int(q > 0), "p4": abs(p - pr) / S_OUT <= DELTA,
                     "intref": qi, "sim": sim[i]["q"],
                     "bate_intref": q == qi, "bate_sim": q == sim[i]["q"]})
        if len(regs) % 100 == 0:
            print(f"  {len(regs)}/{len(casos)}")
    ser.close()

    n = len(regs)
    h = regs[:600]
    ds = np.array([r["d_rede"] for r in h])
    lat = np.array([r["us"] for r in regs])[1:]
    acc = sum(r["cls"] == r["rot"] for r in h)
    xr, ar = regs[600], regs[601]

    print("\n" + "=" * 66)
    print("CEGIS ITERACAO 1 - MEDIDO NO DISPOSITIVO")
    print("=" * 66)
    print(f"medidos {n}/{len(casos)} | falhas {len(falhas)}")
    print(f"dispositivo vs intref v2 : {sum(r['bate_intref'] for r in regs)}/{n}")
    print(f"dispositivo vs simulacao : {sum(r['bate_sim'] for r in regs)}/{n}")
    print(f"\nC1 x*       : delta {xr['d_rede']:.3f} LSB  q={xr['q']}  "
          f"{'PASSA' if xr['p4'] else 'FALHA'}   (simulado 1.079, q=95)")
    print(f"C2 hold-out : media {ds.mean():.3f} | p95 {np.percentile(ds,95):.3f} "
          f"| max {ds.max():.3f} | violacoes {sum(not r['p4'] for r in h)}/600   "
          f"(simulado max 4.795)")
    print(f"C3 acuracia : {acc}/600 ({100*acc/600:.2f}%)   (simulado 466)")
    print(f"all_rail    : delta {ar['d_rede']:.3f} LSB  q={ar['q']}  "
          f"{'PASSA' if ar['p4'] else 'FALHA'}   (simulado 7.970, q=109)")
    print(f"\nlatencia (sem 1o invoke): min {lat.min()} | mediana {np.median(lat):.0f} "
          f"| p95 {np.percentile(lat,95):.0f} | max {lat.max()} us")
    print(f"1o invoke: {regs[0]['us']} us")

    div = [r["nome"] for r in regs if not r["bate_intref"]]
    if div:
        print(f"\nDIVERGENTES dispositivo vs intref: {div[:10]}")

    json.dump({"resumo": {"n": n, "falhas": falhas,
                          "bate_intref": sum(r["bate_intref"] for r in regs),
                          "bate_sim": sum(r["bate_sim"] for r in regs),
                          "x_star": xr, "all_rail": ar,
                          "holdout_max": float(ds.max()),
                          "holdout_media": float(ds.mean()),
                          "holdout_violacoes": sum(not r["p4"] for r in h),
                          "acuracia": acc,
                          "lat_mediana": float(np.median(lat)),
                          "lat_min": int(lat.min()), "lat_max": int(lat.max()),
                          "lat_p95": float(np.percentile(lat, 95)),
                          "primeiro_invoke": regs[0]["us"]},
               "registros": regs},
              open(BASE / "holdout_v2_resultado.json", "w", encoding="utf-8"), indent=2)
    print(f"\nArtefato: {BASE/'holdout_v2_resultado.json'}")


if __name__ == "__main__":
    main()