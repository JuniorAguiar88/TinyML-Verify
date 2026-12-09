#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""discriminar_AB_numpy.py - busca massiva vetorizada para discriminar semânticas A e B."""
import json, time
from pathlib import Path
import numpy as np
import serial

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
S_IN, ZP_IN = 0.030882352963089943, -128
I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1
M31 = 1 << 31
PORT, BAUD, TIMEOUT = "COM8", 115200, 5.0
BATCH = 2000
MAX_BATCHES = 500  # 1M vetores no total

P2 = json.load(open(BASE / "requant_params_v2.json", encoding="utf-8"))
LUT = np.array(P2["logistic"]["lut"], dtype=np.int8)

# Pré-extrair pesos e parâmetros como arrays NumPy
layers = []
for L in P2["camadas"]:
    ni, no = L["n_in"], L["n_out"]
    w = np.array(L["w"], dtype=np.int8).reshape(no, ni)
    b = np.array(L["b"], dtype=np.int32)
    mult = np.array(L["mult"], dtype=np.int64)
    shift = np.array(L["shift"], dtype=np.int64)
    layers.append({
        "w": w, "b": b, "mult": mult, "shift": shift,
        "in_zp": L["in_zp"], "out_zp": L["out_zp"],
        "act_min": L["act_min"], "act_max": L["act_max"]
    })

def srdhm_floor(prod):
    """Semântica A: shift aritmético após bias."""
    bias = np.where(prod >= 0, 1 << 30, 1 - (1 << 30))
    n = prod + bias
    return n >> 31

def srdhm_trunc(prod):
    """Semântica B: bias + truncamento em direção a zero."""
    bias = np.where(prod >= 0, 1 << 30, 1 - (1 << 30))
    n = prod + bias
    abs_n = np.abs(n)
    q = abs_n // M31
    return np.where(n >= 0, q, -q)

def pot_halfup(hi, e):
    """Semântica A: meio-para-cima."""
    if e == 0: return hi
    return (hi + (1 << (e - 1))) >> e

def pot_std(hi, e):
    """Semântica B: limiar gemmlowp."""
    if e == 0: return hi
    mask = (1 << e) - 1
    rem = hi & mask
    thr = (mask >> 1) + (hi < 0).astype(np.int64)
    return (hi >> e) + (rem > thr).astype(np.int64)

def forward_batch(X_batch, srdhm_fn, pot_fn):
    """Forward vetorizado para um lote de entradas (N, 187)."""
    a = X_batch.astype(np.int64)
    for L in layers[:-1]:
        w, b, mult, shift = L["w"], L["b"], L["mult"], L["shift"]
        izp, ozp = L["in_zp"], L["out_zp"]
        lo, hi_clamp = L["act_min"], L["act_max"]
        
        xs = a - izp  # (N, n_in)
        acc = xs @ w.T.astype(np.int64) + b.astype(np.int64)  # (N, n_out)
        
        left = np.maximum(shift, 0)
        right = np.maximum(-shift, 0)
        
        prod = acc * mult.astype(np.int64) * (1 << left).astype(np.int64)
        hi = srdhm_fn(prod)
        
        r = np.zeros_like(hi)
        for j in range(hi.shape[1]):
            r[:, j] = pot_fn(hi[:, j], right[j]) + ozp
        
        r = np.clip(r, lo, hi_clamp)
        a = r
    
    # Camada de saída
    L = layers[-1]
    w, b, mult, shift = L["w"], L["b"], L["mult"], L["shift"]
    izp, ozp = L["in_zp"], L["out_zp"]
    lo, hi_clamp = L["act_min"], L["act_max"]
    
    xs = a - izp
    acc = xs @ w.T.astype(np.int64) + b.astype(np.int64)
    
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    
    prod = acc * mult.astype(np.int64) * (1 << left).astype(np.int64)
    hi = srdhm_fn(prod)
    
    r = pot_fn(hi[:, 0], right[0]) + ozp
    r = np.clip(r, lo, hi_clamp)
    
    idx = r + 128
    return LUT[idx]

def quant(v):
    q = np.rint(np.asarray(v, dtype=np.float64) / S_IN).astype(np.int64) + ZP_IN
    return np.clip(q, -128, 127).astype(np.int8)

print("=== BUSCA MASSIVA VETORIZADA ===")
rng = np.random.default_rng(42)
cands = []
total_tested = 0

for batch_i in range(MAX_BATCHES):
    X_batch = rng.integers(-128, 128, size=(BATCH, 187), dtype=np.int8)
    q_A = forward_batch(X_batch, srdhm_floor, pot_halfup)
    q_B = forward_batch(X_batch, srdhm_trunc, pot_std)
    
    diff_idx = np.where(q_A != q_B)[0]
    for i in diff_idx:
        if len(cands) >= 24: break
        cands.append({
            "tag": f"rand_batch{batch_i}[{i}]",
            "x": X_batch[i].tolist(),
            "A": int(q_A[i]),
            "B": int(q_B[i])
        })
    
    total_tested += BATCH
    if len(cands) >= 24:
        print(f"  {total_tested} vetores testados, {len(cands)} discriminadores encontrados")
        break
    if batch_i % 50 == 0:
        print(f"  {total_tested} vetores testados, {len(cands)} discriminadores")

print(f"\nTotal: {total_tested} vetores, {len(cands)} discriminadores")

if not cands:
    print("Nenhum discriminador encontrado em 1M de vetores. Registrando ambiguidade.")
    json.dump({"status": "ambiguous", "tested": total_tested},
              open(BASE / "discriminacao_AB_numpy.json", "w"), indent=2)
    raise SystemExit

json.dump(cands, open(BASE / "discriminantes_numpy.json", "w"), indent=2)

# Medição no dispositivo
print("\n=== MEDIÇÃO NO DISPOSITIVO ===")
def ready(ser, timeout=25):
    print("Aguardando firmware... (aperte EN)")
    fim, buf = time.time() + timeout, b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            if "READY" in buf.decode(errors="replace"):
                for ln in buf.decode(errors="replace").split("\n"):
                    if "READY" in ln:
                        print("  " + ln.strip())
                        if "model=11408" not in ln: return False
                return True
        time.sleep(0.05)
    return False

def enviar(ser, xq):
    pay = b"V" + bytes(int(v) & 0xFF for v in xq)
    ser.reset_input_buffer(); ser.write(pay); ser.flush()
    fim, buf = time.time() + TIMEOUT, b""
    while time.time() < fim:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                s = ln.decode(errors="replace").strip()
                if s.startswith("q:") and " us:" in s:
                    try: return int(s.split()[0][2:]), int(s.split()[1][3:])
                    except: pass
        else: time.sleep(0.001)
    return None, None

ser = serial.Serial(PORT, BAUD, timeout=TIMEOUT)
time.sleep(1.0)
if not ready(ser): ser.close(); raise SystemExit

va = vb = 0
res = []
for c in cands:
    q, us = enviar(ser, c["x"])
    if q is None: continue
    ma, mb = (q == c["A"]), (q == c["B"])
    va += ma; vb += mb
    res.append({**c, "device": q, "bate_A": ma, "bate_B": mb})
    print(f"  {c['tag']:20s} device={q:5d}  A={c['A']:5d} {'OK' if ma else '--'}  B={c['B']:5d} {'OK' if mb else '--'}")
ser.close()

n = len(res)
print(f"\nA reproduz o dispositivo em {va}/{n}")
print(f"B reproduz o dispositivo em {vb}/{n}")
if va == n and vb < n: print(">>> SEMÂNTICA A: floor + halfup")
elif vb == n and va < n: print(">>> SEMÂNTICA B: trunc + std")
elif va == n and vb == n: print(">>> Ainda indistinguível")
else: print(">>> Nenhuma reproduz tudo")

json.dump(res, open(BASE / "discriminacao_AB_numpy.json", "w"), indent=2)