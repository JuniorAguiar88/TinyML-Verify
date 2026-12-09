#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gerar_ood_fisiologico.py  --  VIII.VI.1 (renumerada)

Constroi e injeta eventos fisiologicos fora da distribuicao (OOD) para
obter um contraexemplo x* clinicamente interpretavel que viole P4.

Tres familias, ausentes dos 23 registros e da calibracao:
  eletrodo    : transiente abrupto de queda de contato (lead-off), explora
                a regiao de codigos baixos [-128,-54] nunca exercitada.
  marcapasso  : espicula estreita (1-3 amostras) de alta amplitude.
  flutter     : ondas em dente de serra a 240-360 bpm.

Fase A (offline): gera candidatos, computa oraculo float32 e margem.
Fase B (no laco): injeta no ESP32, mede Δ_rede, Δ_total, latencia.
"""
import json, time, sys
from pathlib import Path
import numpy as np
import serial

base = Path(__file__).resolve().parent
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
DELTA = 8.0
N, FS = 187, 360.0
PORT, BAUD = "COM8", 115200

# Nivel do segmento T-P, estimado do minimo observado no hold-out (2,325 mV).
# Ajuste aqui se quiser outro ponto de partida fisiologico.
BASELINE = 2.5

INJETAR = True   # coloque False para rodar apenas a Fase A (offline)


def quant(v):
    q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    return np.clip(q, -128, 127).astype(np.int8)

def dequant(xq):
    return (xq.astype(np.float32) - ZP_IN) * S_IN

def saturacao_mV(v):
    v = np.asarray(v, dtype=np.float64)
    return int(np.count_nonzero((v < 0.0) | (v > 7.875)))

def carregar_pesos(p):
    d = json.load(open(p, encoding="utf-8"))
    return {k: np.array(v["data"], dtype=np.float32) for k, v in d.items()}

def forward(x_mV, w):
    x = np.asarray(x_mV, dtype=np.float32)
    h1 = np.maximum(0, x @ w["dense_1/kernel"] + w["dense_1/bias"])
    h2 = np.maximum(0, h1 @ w["dense_2/kernel"] + w["dense_2/bias"])
    z = float((h2 @ w["output/kernel"] + w["output/bias"])[0])
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -88.0, 88.0))))


# ------------------------- familias OOD -------------------------
def fam_eletrodo():
    """Queda abrupta de contato: um segmento colapsa para o trilho inferior."""
    cands = []
    for drop in (0.0, 0.8, 2.0):
        for wd in (12, 60):
            for pos in (40, 120):
                x = np.full(N, BASELINE) + 0.05*np.sin(2*np.pi*np.arange(N)/N)
                x[pos:pos+wd] = drop
                cands.append((x, {"familia":"eletrodo","drop_mV":drop,"width":wd,"pos":pos}))
    return cands

def fam_marcapasso():
    """Espicula estreita de alta amplitude (satura acima de 7,875 mV)."""
    cands = []
    for amp in (7.875, 8.5, 10.0):
        for wd in (1, 2, 3):
            x = np.full(N, BASELINE)
            x[93:93+wd] = amp
            cands.append((x, {"familia":"marcapasso","amp_mV":amp,"width":wd,"pos":93}))
    return cands

def fam_flutter():
    """Dente de serra em frequencia de flutter atrial."""
    cands = []
    for bpm in (240, 300, 360):
        for amp in (0.5, 1.0, 2.0):
            t = np.arange(N)/FS
            phase = (t*bpm/60.0) % 1.0
            x = BASELINE + amp*(1.0 - 2.0*phase)
            cands.append((x, {"familia":"flutter","bpm":bpm,"amp_mV":amp}))
    return cands


# ------------------------- Fase A: oraculo -------------------------
def fase_A(w, cands):
    regs = []
    for i, (x_mV, meta) in enumerate(cands):
        xq = quant(x_mV)
        p_raw  = forward(x_mV, w)
        p_rede = forward(dequant(xq), w)
        regs.append({
            "indice": i, "meta": meta,
            "x_mV": [float(v) for v in x_mV],
            "x_int8": [int(v) for v in xq],
            "p_f32_raw": p_raw, "p_f32_rede": p_rede,
            "margem_rede_lsb": abs(p_rede-0.5)/S_OUT,
            "codigo_min": int(xq.min()), "codigo_max": int(xq.max()),
            "explora_regiao_inferior": bool(xq.min() < -53),
            "saturacao": saturacao_mV(x_mV),
        })
    return regs


# ------------------------- Fase B: injecao -------------------------
def aguardar_ready(ser, timeout=20):
    print("Aguardando firmware... (aperte o botao EN do ESP32 agora)")
    fim, buf = time.time()+timeout, b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            if b"READY" in buf:
                for ln in buf.decode(errors="replace").split("\n"):
                    if "READY" in ln:
                        print("  "+ln.strip())
                if ser.in_waiting: ser.read(ser.in_waiting)
                return True
        time.sleep(0.05)
    return False

def enviar(ser, xq, tentativas=2):
    payload = b"V" + bytes(int(v)&0xFF for v in xq)
    for _ in range(tentativas+1):
        ser.reset_input_buffer(); ser.write(payload); ser.flush()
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
                        except Exception:
                            pass
            else:
                time.sleep(0.001)
    return None, None


def fase_B(ser, regs):
    print(f"\nInjetando {len(regs)} candidatos no ESP32...")
    for r in regs:
        xq = np.array(r["x_int8"], dtype=np.int8)
        q, us = enviar(ser, xq)
        if q is None:
            r["ok"] = False
            continue
        p_esp = (q - ZP_OUT)*S_OUT
        r.update({
            "ok": True, "q_esp32": q, "p_esp32": p_esp, "latencia_us": us,
            "delta_rede_lsb": abs(p_esp - r["p_f32_rede"])/S_OUT,
            "delta_total_lsb": abs(p_esp - r["p_f32_raw"])/S_OUT,
            "classe_esp32": int(q > 0),
            "classe_f32_rede": int(r["p_f32_rede"] > 0.5),
            "p4_ok": abs(p_esp - r["p_f32_rede"])/S_OUT <= DELTA,
        })
    return regs


def main():
    w = carregar_pesos(base/"pesos_float32.json")
    cands = fam_eletrodo() + fam_marcapasso() + fam_flutter()
    print(f"Candidatos gerados: {len(cands)}")

    regs = fase_A(w, cands)
    regs.sort(key=lambda r: r["margem_rede_lsb"])
    print("\n=== FASE A (oraculo) — candidatos por margem crescente ===")
    for r in regs:
        m = r["meta"]
        print(f"  [{r['indice']:2d}] {m['familia']:<11} margem {r['margem_rede_lsb']:7.2f} LSB  "
              f"cod [{r['codigo_min']:4d},{r['codigo_max']:3d}]  "
              f"regiao_inf {int(r['explora_regiao_inferior'])}  sat {r['saturacao']}")

    with open(base/"ood_fase_A.json", "w", encoding="utf-8") as f:
        json.dump(regs, f, indent=2)
    print(f"\nFase A salva em {base/'ood_fase_A.json'}")

    if not INJETAR:
        print("INJETAR=False: Fase B pulada.")
        return

    try:
        ser = serial.Serial(PORT, BAUD, timeout=5.0)
    except serial.SerialException as e:
        print(f"\nNao consegui abrir {PORT}: {e}")
        print("Feche o monitor serial do PlatformIO/VS Code e rode de novo.")
        return
    time.sleep(1.0)
    if not aguardar_ready(ser):
        print("Firmware nao respondeu READY. Abortando Fase B.")
        ser.close(); return

    regs = fase_B(ser, regs)
    ser.close()

    medidos = [r for r in regs if r.get("ok")]
    viol = [r for r in medidos if not r["p4_ok"]]
    print(f"\n=== FASE B — {len(medidos)} medidos, {len(viol)} violacoes de P4 ===")
    medidos.sort(key=lambda r: r["delta_rede_lsb"], reverse=True)
    for r in medidos:
        m = r["meta"]
        print(f"  [{r['indice']:2d}] {m['familia']:<11} Δ_rede {r['delta_rede_lsb']:7.2f}  "
              f"Δ_total {r['delta_total_lsb']:7.2f}  q_esp {r['q_esp32']:4d}  "
              f"p_esp {r['p_esp32']:.4f}  {'VIOLA' if not r['p4_ok'] else 'ok   '}")

    with open(base/"ood_fisiologico.json", "w", encoding="utf-8") as f:
        json.dump(regs, f, indent=2)
    print(f"\nResultado completo em {base/'ood_fisiologico.json'}")

    if viol:
        pior = max(viol, key=lambda r: r["delta_rede_lsb"])
        pior = {k: pior[k] for k in ("indice","meta","x_int8","x_mV","p_f32_rede","p_f32_raw",
                                     "p_esp32","q_esp32","delta_rede_lsb","delta_total_lsb",
                                     "margem_rede_lsb","explora_regiao_inferior","saturacao")}
        pior["delta_limite_lsb"] = DELTA
        pior.update({"s_in":S_IN,"zp_in":ZP_IN,"s_out":S_OUT,"zp_out":ZP_OUT})
        with open(base/"ood_contraexemplo.json", "w", encoding="utf-8") as f:
            json.dump(pior, f, indent=2)
        print(f"\n>>> CONTRAEXEMPLO para a Fase B do protocolo (ESBMC):")
        print(f"    familia {pior['meta']['familia']}, indice {pior['indice']}, "
              f"Δ_rede {pior['delta_rede_lsb']:.2f} LSB")
        print(f"    salvo em {base/'ood_contraexemplo.json'}")
    else:
        print("\nNenhuma violacao de P4 nesta varredura. Ajuste os parametros "
              "das familias (BASELINE, drops, amps) e rode de novo.")


if __name__ == "__main__":
    main()