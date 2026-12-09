#!/usr/bin/env python3
"""
Caracterizacao HIL no conjunto hold-out (600 vetores reais do MIT-BIH).
Entrega as metricas da Secao VIII.V e o pior contraexemplo para o ciclo CEGIS.
"""

import json
import time
from pathlib import Path

import numpy as np
import serial

# --- contrato de quantizacao medido no artefato (SHA a09bca37...) ---
S_IN, ZP_IN = 0.030882352963089943, -128
S_OUT, ZP_OUT = 0.00390625, -128
DELTA_LSB = 8.0

PORT, BAUD, TIMEOUT = "COM8", 115200, 5.0


def carregar_pesos(p):
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {k: np.array(v["data"], dtype=np.float32) for k, v in d.items()}


def forward(x_187, w):
    """x_187: vetor float32 de 187 amostras em mV. Retorna probabilidade."""
    x = np.asarray(x_187, dtype=np.float32)
    h1 = np.maximum(0, x @ w["dense_1/kernel"] + w["dense_1/bias"])
    h2 = np.maximum(0, h1 @ w["dense_2/kernel"] + w["dense_2/bias"])
    z = float((h2 @ w["output/kernel"] + w["output/bias"])[0])
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -88.0, 88.0))))


def quantizar_entrada(x_mv):
    q = np.rint(np.asarray(x_mv, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    sat = int(np.count_nonzero((q < -128) | (q > 127)))
    return np.clip(q, -128, 127).astype(np.int8), sat


def dequantizar_entrada(x_q):
    return (x_q.astype(np.float32) - ZP_IN) * S_IN


def dequantizar_saida(q):
    return (int(q) - ZP_OUT) * S_OUT


def aguardar_ready(ser, timeout=20.0):
    print("Aguardando firmware... (aperte o botao EN do ESP32 agora)")
    fim = time.time() + timeout
    buf = b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            txt = buf.decode(errors="replace")
            if "READY" in txt:
                for ln in txt.split("\n"):
                    if "READY" in ln:
                        print("  " + ln.strip())
                if ser.in_waiting:
                    ser.read(ser.in_waiting)
                return True
        time.sleep(0.05)
    print("Timeout: o firmware nao emitiu READY.")
    return False


def enviar_vetor(ser, x_q, tentativas=2):
    payload = b"V" + bytes(int(v) & 0xFF for v in x_q)
    for t in range(tentativas + 1):
        ser.reset_input_buffer()
        ser.write(payload)
        ser.flush()
        fim = time.time() + TIMEOUT
        buf = b""
        while time.time() < fim:
            if ser.in_waiting:
                buf += ser.read(ser.in_waiting)
                while b"\n" in buf:
                    linha, buf = buf.split(b"\n", 1)
                    s = linha.decode(errors="replace").strip()
                    if s.startswith("q:") and " us:" in s:
                        try:
                            a, b = s.split()[:2]
                            return int(a[2:]), int(b[3:]), t
                        except (ValueError, IndexError):
                            pass
            else:
                time.sleep(0.001)
    return None, None, tentativas


def pct(vals, p):
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p))


def main():
    base = Path(__file__).resolve().parent
    raiz = base.parent

    w = carregar_pesos(base / "pesos_float32.json")
    X = np.load(raiz / "dataset" / "X_test.npy")
    y = np.load(raiz / "dataset" / "y_test.npy").astype(int)
    print(f"X_test {X.shape} {X.dtype} | y_test {y.shape}")
    print(f"faixa de entrada: [{X.min():.4f}, {X.max():.4f}] mV")

    n = len(X)
    xq, sat_total, amostras_sat = [], 0, 0
    for i in range(n):
        q, s = quantizar_entrada(X[i])
        xq.append(q)
        sat_total += s
        amostras_sat += int(s > 0)
    xq = np.array(xq, dtype=np.int8)
    print(f"codigos INT8 observados: [{xq.min()}, {xq.max()}]")
    print(f"amostras saturadas: {sat_total} em {n*187} | vetores afetados: {amostras_sat}/{n}")

    print("\nCalculando oraculo float32 (rede e pipeline)...")
    p_rede = np.array([forward(dequantizar_entrada(xq[i]), w) for i in range(n)])
    p_raw = np.array([forward(X[i], w) for i in range(n)])

    try:
        ser = serial.Serial(PORT, BAUD, timeout=TIMEOUT)
    except serial.SerialException as e:
        print(f"ERRO ao abrir {PORT}: {e}")
        print("Feche o monitor serial do PlatformIO/VS Code e tente de novo.")
        return
    time.sleep(1.0)
    if not aguardar_ready(ser):
        ser.close()
        return

    print(f"\nEnviando {n} vetores ao ESP32...")
    registros, falhas = [], []
    for i in range(n):
        q_esp, us, tent = enviar_vetor(ser, xq[i])
        if q_esp is None:
            falhas.append(i)
            continue
        p_esp = dequantizar_saida(q_esp)
        d_rede = abs(p_esp - p_rede[i]) / S_OUT
        d_total = abs(p_esp - p_raw[i]) / S_OUT
        registros.append({
            "indice": i,
            "rotulo": int(y[i]),
            "q_esp32": int(q_esp),
            "p_esp32": float(p_esp),
            "p_f32_rede": float(p_rede[i]),
            "p_f32_raw": float(p_raw[i]),
            "delta_rede_lsb": float(d_rede),
            "delta_total_lsb": float(d_total),
            "latencia_us": int(us),
            "retries": int(tent),
            "classe_esp32": int(q_esp > 0),
            "classe_f32_rede": int(p_rede[i] > 0.5),
            "classe_f32_raw": int(p_raw[i] > 0.5),
            "p4_rede_ok": bool(d_rede <= DELTA_LSB),
            "p4_total_ok": bool(d_total <= DELTA_LSB),
        })
        if len(registros) % 100 == 0:
            print(f"  {len(registros)}/{n}")
    ser.close()

    if not registros:
        print("Nenhuma resposta do dispositivo. Nada gravado.")
        return

    dr = [r["delta_rede_lsb"] for r in registros]
    dt = [r["delta_total_lsb"] for r in registros]
    lat = [r["latencia_us"] for r in registros]
    lat_sem_frio = lat[1:] if len(lat) > 1 else lat
    m = len(registros)

    vio_rede = [r for r in registros if not r["p4_rede_ok"]]
    vio_total = [r for r in registros if not r["p4_total_ok"]]
    flip_rede = [r for r in registros if r["classe_esp32"] != r["classe_f32_rede"]]
    flip_raw = [r for r in registros if r["classe_esp32"] != r["classe_f32_raw"]]

    acc_esp = sum(r["classe_esp32"] == r["rotulo"] for r in registros) / m
    acc_red = sum(r["classe_f32_rede"] == r["rotulo"] for r in registros) / m
    acc_raw = sum(r["classe_f32_raw"] == r["rotulo"] for r in registros) / m

    pior = max(registros, key=lambda r: r["delta_total_lsb"])
    contraexemplo = {
        "origem": "X_test.npy (hold-out MIT-BIH)",
        "indice": pior["indice"],
        "rotulo": pior["rotulo"],
        "x_int8": [int(v) for v in xq[pior["indice"]]],
        "x_mv": [float(v) for v in X[pior["indice"]]],
        "q_esp32": pior["q_esp32"],
        "p_esp32": pior["p_esp32"],
        "p_f32_rede": pior["p_f32_rede"],
        "p_f32_raw": pior["p_f32_raw"],
        "delta_rede_lsb": pior["delta_rede_lsb"],
        "delta_total_lsb": pior["delta_total_lsb"],
        "delta_limite_lsb": DELTA_LSB,
        "s_in": S_IN, "zp_in": ZP_IN, "s_out": S_OUT, "zp_out": ZP_OUT,
    }

    resumo = {
        "n_vetores": m,
        "falhas_serial": falhas,
        "retries_total": sum(r["retries"] for r in registros),
        "entrada": {
            "mv_min": float(X.min()), "mv_max": float(X.max()),
            "codigo_min": int(xq.min()), "codigo_max": int(xq.max()),
            "amostras_saturadas": sat_total,
            "vetores_com_saturacao": amostras_sat,
        },
        "delta_rede_lsb": {"media": float(np.mean(dr)), "max": float(np.max(dr)),
                           "dp": float(np.std(dr)), "p95": pct(dr, 95)},
        "delta_total_lsb": {"media": float(np.mean(dt)), "max": float(np.max(dt)),
                            "dp": float(np.std(dt)), "p95": pct(dt, 95)},
        "p4": {"delta_lsb": DELTA_LSB,
               "violacoes_rede": len(vio_rede), "taxa_rede": len(vio_rede) / m,
               "violacoes_total": len(vio_total), "taxa_total": len(vio_total) / m},
        "trocas_classe": {"vs_f32_rede": len(flip_rede), "vs_f32_raw": len(flip_raw)},
        "acuracia_holdout": {"esp32": acc_esp, "oraculo_rede": acc_red, "oraculo_raw": acc_raw},
        "latencia_us": {"min": int(np.min(lat_sem_frio)), "mediana": pct(lat_sem_frio, 50),
                        "media": float(np.mean(lat_sem_frio)), "p95": pct(lat_sem_frio, 95),
                        "max": int(np.max(lat_sem_frio)), "primeiro_invoke": int(lat[0])},
    }

    dumps = lambda o, f: json.dump(o, f, indent=2, ensure_ascii=False,
                                   default=lambda x: x.item() if hasattr(x, "item") else str(x))

    with open(base / "holdout_resultado.json", "w", encoding="utf-8") as f:
        dumps({"resumo": resumo, "registros": registros}, f)
    with open(base / "holdout_contraexemplo.json", "w", encoding="utf-8") as f:
        dumps(contraexemplo, f)
    with open(base / "holdout_resultado.csv", "w", encoding="utf-8") as f:
        f.write("indice,rotulo,q_esp32,p_esp32,p_f32_rede,p_f32_raw,"
                "delta_rede_lsb,delta_total_lsb,latencia_us,classe_esp32,"
                "classe_f32_raw,p4_rede_ok,p4_total_ok\n")
        for r in registros:
            f.write(f"{r['indice']},{r['rotulo']},{r['q_esp32']},{r['p_esp32']:.6f},"
                    f"{r['p_f32_rede']:.6f},{r['p_f32_raw']:.6f},{r['delta_rede_lsb']:.3f},"
                    f"{r['delta_total_lsb']:.3f},{r['latencia_us']},{r['classe_esp32']},"
                    f"{r['classe_f32_raw']},{r['p4_rede_ok']},{r['p4_total_ok']}\n")

    print("\n" + "=" * 68)
    print("HOLD-OUT MIT-BIH - HIL ESP32 (Secao VIII.V)")
    print("=" * 68)
    print(f"vetores medidos: {m}/{n} | falhas serial: {len(falhas)}")
    print(f"entrada: [{X.min():.4f}, {X.max():.4f}] mV -> codigos [{xq.min()}, {xq.max()}]")
    print(f"saturacao: {sat_total} amostras em {n*187} ({amostras_sat} vetores)")
    print(f"\nDelta_rede  (isola a aritmetica da rede):")
    print(f"  media {np.mean(dr):.3f} | max {np.max(dr):.3f} | p95 {pct(dr,95):.3f} LSB")
    print(f"Delta_total (pipeline completo):")
    print(f"  media {np.mean(dt):.3f} | max {np.max(dt):.3f} | p95 {pct(dt,95):.3f} LSB")
    print(f"\nP4 (delta <= {DELTA_LSB:.0f} LSB):")
    print(f"  violacoes rede : {len(vio_rede)}/{m} ({100*len(vio_rede)/m:.2f}%)")
    print(f"  violacoes total: {len(vio_total)}/{m} ({100*len(vio_total)/m:.2f}%)")
    print(f"\nTrocas de classe: vs f32_rede {len(flip_rede)} | vs f32_raw {len(flip_raw)}")
    print(f"\nAcuracia no hold-out:")
    print(f"  ESP32 INT8      : {100*acc_esp:.2f}%")
    print(f"  oraculo (deq)   : {100*acc_red:.2f}%")
    print(f"  oraculo (raw mV): {100*acc_raw:.2f}%   <- artigo reporta 82.00%")
    print(f"\nLatencia (sem o 1o invoke): min {np.min(lat_sem_frio)} us | "
          f"mediana {pct(lat_sem_frio,50):.0f} us | p95 {pct(lat_sem_frio,95):.0f} us | "
          f"max {np.max(lat_sem_frio)} us")
    print(f"  1o invoke (cold start): {lat[0]} us")
    print(f"\nPior caso: indice {pior['indice']}, rotulo {pior['rotulo']}, "
          f"delta_total {pior['delta_total_lsb']:.2f} LSB, q_esp32 {pior['q_esp32']}")
    print("\nArquivos:")
    for nome in ("holdout_resultado.json", "holdout_resultado.csv", "holdout_contraexemplo.json"):
        print("  " + str(base / nome))
    print("=" * 68)


if __name__ == "__main__":
    main()