#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gerar_ood_v2.py -- eventos OOD superpostos a batimentos reais.

Alvo do mecanismo: drive coerente alto -> saturacao das ativacoes INT8
entre camadas, enquanto o float32 nao satura. Familias:
  rail      : segmento no trilho superior (7,875 mV), sem perda de entrada.
              Isola a aritmetica da rede. Alvo de P4.
  gain      : excursao do batimento amplificada e grampeada. Perda de entrada.
  dc        : degrau abrupto de linha de base (mau contato).
  pm        : espicula de marcapasso, amplitude acima da faixa.
  flutter   : dente de serra superposto ao batimento.
  anchor    : all_max, ancora de sanidade (esperado ~12,97 LSB).
"""
import json, time
from pathlib import Path
import numpy as np
import serial

base = Path(__file__).resolve().parent
raiz = base.parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
DELTA, N, FS = 8.0, 187, 360.0
RAIL = 7.875
PORT, BAUD = "COM8", 115200


def quant(v):
    q = np.rint(np.asarray(v, dtype=np.float64)/S_IN).astype(np.int64) + ZP_IN
    return np.clip(q, -128, 127).astype(np.int8)

def dequant(xq):
    return (xq.astype(np.float32) - ZP_IN)*S_IN

def sat_mV(v):
    v = np.asarray(v, dtype=np.float64)
    return int(np.count_nonzero((v < 0.0) | (v > RAIL)))

def pesos(p):
    d = json.load(open(p, encoding="utf-8"))
    return {k: np.array(v["data"], dtype=np.float32) for k, v in d.items()}

def forward(x_mV, w):
    x = np.asarray(x_mV, dtype=np.float32)
    h1 = np.maximum(0, x @ w["dense_1/kernel"] + w["dense_1/bias"])
    h2 = np.maximum(0, h1 @ w["dense_2/kernel"] + w["dense_2/bias"])
    z = float((h2 @ w["output/kernel"] + w["output/bias"])[0])
    return float(1.0/(1.0+np.exp(-np.clip(z, -88.0, 88.0))))


def candidatos(w):
    X = np.load(raiz/"dataset"/"X_test.npy")
    marg = [abs(forward(X[i], w)-0.5)/S_OUT for i in range(len(X))]
    i_fragil = int(np.argmin(marg))
    c0, c1 = X[i_fragil].copy(), X[0].copy()
    print(f"carrier fragil: X_test[{i_fragil}], margem {marg[i_fragil]:.3f} LSB")
    print(f"carrier tipico: X_test[0], margem {marg[0]:.3f} LSB")

    C = []
    for nome, c in (("fragil", c0), ("tipico", c1)):
        for wd in (20, 40, 60, 93, 140, 187):
            x = c.copy(); pos = (N-wd)//2
            x[pos:pos+wd] = RAIL
            C.append((x, {"familia":"rail","carrier":nome,"width":wd}))
        for k in (1.5, 2.0, 3.0, 4.0):
            b = float(c.min())
            C.append((b + k*(c-b), {"familia":"gain","carrier":nome,"k":k}))

    b0 = float(c0.min())
    for step in (2.0, 4.0, 6.0):
        for wd in (60, 187):
            x = c0.copy(); pos = (N-wd)//2
            x[pos:pos+wd] = np.minimum(x[pos:pos+wd]+step, RAIL)
            C.append((x, {"familia":"dc","step_mV":step,"width":wd}))

    for amp in (7.875, 10.0, 15.0):
        for wd in (1, 2, 3):
            x = c0.copy(); x[80:80+wd] = amp
            C.append((x, {"familia":"pm","amp_mV":amp,"width":wd}))

    for amp in (1.0, 2.0, 4.0):
        t = np.arange(N)/FS
        x = np.clip(c0 + amp*(1.0-2.0*((t*5.0) % 1.0)), 0.0, RAIL)
        C.append((x, {"familia":"flutter","amp_mV":amp,"bpm":300}))

    C.append((np.full(N, RAIL), {"familia":"anchor","nome":"all_max"}))
    return C


def fase_A(w, C):
    R = []
    for i, (x, meta) in enumerate(C):
        xq = quant(x)
        pr, pd = forward(x, w), forward(dequant(xq), w)
        R.append({"indice":i, "meta":meta,
                  "x_mV":[float(v) for v in x], "x_int8":[int(v) for v in xq],
                  "p_f32_raw":pr, "p_f32_rede":pd,
                  "margem_rede_lsb":abs(pd-0.5)/S_OUT,
                  "codigo_min":int(xq.min()), "codigo_max":int(xq.max()),
                  "n_no_trilho":int(np.count_nonzero(xq == 127)),
                  "saturacao":sat_mV(x)})
    return R


def ready(ser, timeout=20):
    print("Aguardando firmware... (aperte o botao EN do ESP32 agora)")
    fim, buf = time.time()+timeout, b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            if b"READY" in buf:
                for ln in buf.decode(errors="replace").split("\n"):
                    if "READY" in ln: print("  "+ln.strip())
                if ser.in_waiting: ser.read(ser.in_waiting)
                return True
        time.sleep(0.05)
    return False

def enviar(ser, xq, tent=2):
    pay = b"V" + bytes(int(v) & 0xFF for v in xq)
    for _ in range(tent+1):
        ser.reset_input_buffer(); ser.write(pay); ser.flush()
        fim, buf = time.time()+5.0, b""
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
                        except Exception: pass
            else: time.sleep(0.001)
    return None, None


def main():
    w = pesos(base/"pesos_float32.json")
    C = candidatos(w)
    R = fase_A(w, C)
    print(f"\ncandidatos: {len(R)}")
    with open(base/"ood_v2_fase_A.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)

    try:
        ser = serial.Serial(PORT, BAUD, timeout=5.0)
    except serial.SerialException as e:
        print(f"Nao abriu {PORT}: {e}. Feche o monitor serial."); return
    time.sleep(1.0)
    if not ready(ser):
        ser.close(); return

    print(f"\nInjetando {len(R)} candidatos...")
    for r in R:
        q, us = enviar(ser, np.array(r["x_int8"], dtype=np.int8))
        if q is None:
            r["ok"] = False; continue
        pe = (q-ZP_OUT)*S_OUT
        r.update({"ok":True, "q_esp32":q, "p_esp32":pe, "latencia_us":us,
                  "delta_rede_lsb":abs(pe-r["p_f32_rede"])/S_OUT,
                  "delta_total_lsb":abs(pe-r["p_f32_raw"])/S_OUT,
                  "classe_esp32":int(q > 0),
                  "classe_f32_rede":int(r["p_f32_rede"] > 0.5),
                  "p4_ok":abs(pe-r["p_f32_rede"])/S_OUT <= DELTA,
                  "pipe_ok":abs(pe-r["p_f32_raw"])/S_OUT <= DELTA})
    ser.close()

    M = [r for r in R if r.get("ok")]
    V4 = [r for r in M if not r["p4_ok"]]
    VP = [r for r in M if not r["pipe_ok"]]
    FL = [r for r in M if r["classe_esp32"] != r["classe_f32_rede"]]

    print(f"\n=== {len(M)} medidos | P4 violadas: {len(V4)} | pipeline violadas: {len(VP)} "
          f"| trocas de classe: {len(FL)} ===")
    for r in sorted(M, key=lambda r: -r["delta_rede_lsb"]):
        m = r["meta"]
        tag = "VIOLA-P4" if not r["p4_ok"] else ("viola-pipe" if not r["pipe_ok"] else "ok")
        extra = " ".join(f"{k}={v}" for k, v in m.items() if k != "familia")
        print(f"  [{r['indice']:2d}] {m['familia']:<8} {extra:<34} "
              f"trilho {r['n_no_trilho']:3d} sat {r['saturacao']:3d} "
              f"marg {r['margem_rede_lsb']:7.2f} "
              f"d_rede {r['delta_rede_lsb']:7.2f} d_tot {r['delta_total_lsb']:7.2f} "
              f"q {r['q_esp32']:4d} {tag}")

    with open(base/"ood_v2_resultado.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)

    def salvar(lista, campo, nome):
        if not lista: return
        p = max(lista, key=lambda r: r[campo])
        d = {k: p[k] for k in ("indice","meta","x_int8","x_mV","p_f32_rede","p_f32_raw",
                               "p_esp32","q_esp32","delta_rede_lsb","delta_total_lsb",
                               "margem_rede_lsb","n_no_trilho","saturacao")}
        d.update({"delta_limite_lsb":DELTA,"s_in":S_IN,"zp_in":ZP_IN,
                  "s_out":S_OUT,"zp_out":ZP_OUT})
        with open(base/nome, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        print(f"\n>>> {nome}: familia {p['meta']['familia']}, indice {p['indice']}, "
              f"{campo} {p[campo]:.2f} LSB")

    salvar(V4, "delta_rede_lsb", "ood_v2_contraexemplo_p4.json")
    salvar(VP, "delta_total_lsb", "ood_v2_contraexemplo_pipeline.json")
    if not V4:
        print("\nSem violacao de P4. Aumente a coerencia do drive: mais amostras "
              "no trilho (rail width maior) ou ganho maior.")


if __name__ == "__main__":
    main()