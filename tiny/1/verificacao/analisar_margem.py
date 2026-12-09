import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
S_OUT, DELTA = 0.00390625, 8.0
R = json.load(open(base / "holdout_resultado.json", encoding="utf-8"))["registros"]
N = len(R)

def m(r, campo):
    return abs(r[campo] - 0.5) / S_OUT

def linha(r):
    return (f"  idx {r['indice']:3d} rot {r['rotulo']} q_esp {r['q_esp32']:4d} "
            f"p_esp {r['p_esp32']:.6f} p_rede {r['p_f32_rede']:.6f} p_raw {r['p_f32_raw']:.6f} "
            f"d_rede {r['delta_rede_lsb']:.3f} d_tot {r['delta_total_lsb']:.3f} "
            f"m_rede {m(r,'p_f32_rede'):.3f} m_raw {m(r,'p_f32_raw'):.3f}")

fl_rede = [r for r in R if r["classe_esp32"] != r["classe_f32_rede"]]
fl_raw = [r for r in R if r["classe_esp32"] != r["classe_f32_raw"]]

print(f"trocas vs f32(dequant) [definicao de P4/P5]: {len(fl_rede)}")
for r in fl_rede:
    print(linha(r))
print(f"  benignas: {sum(r['classe_esp32']==r['rotulo'] for r in fl_rede)} | "
      f"prejudiciais: {sum(r['classe_f32_rede']==r['rotulo'] for r in fl_rede)}")

print(f"\ntrocas vs f32(mV) [pipeline]: {len(fl_raw)}")
for r in fl_raw:
    print(linha(r))
print(f"  benignas: {sum(r['classe_esp32']==r['rotulo'] for r in fl_raw)} | "
      f"prejudiciais: {sum(r['classe_f32_raw']==r['rotulo'] for r in fl_raw)}")

ix_rede = [r["indice"] for r in fl_rede]
ix_raw = [r["indice"] for r in fl_raw]
print(f"\nconjuntos de flips coincidem? {ix_rede == ix_raw}")

m_rede = np.array([m(r, "p_f32_rede") for r in R])
m_raw = np.array([m(r, "p_f32_raw") for r in R])
print("\nmargem ate 0.5, em LSB da saida:")
print(f"  f32(dequant): minima {m_rede.min():.3f} | mediana {np.median(m_rede):.2f}")
print(f"  f32(mV)     : minima {m_raw.min():.3f} | mediana {np.median(m_raw):.2f}")
for k in (1.0, 2.0, 4.0, 5.48, 8.0):
    print(f"  m_rede <= {k:5.2f} LSB : {int((m_rede <= k).sum())}/{N}")

U_le = [r["indice"] for r in R if m(r, "p_f32_rede") <= DELTA]
U_lt = [r["indice"] for r in R if m(r, "p_f32_rede") < DELTA]
print(f"\nU (m_rede <= {DELTA:.0f} LSB): {len(U_le)}/{N} ({100*len(U_le)/N:.2f}%)")
print(f"U (m_rede <  {DELTA:.0f} LSB): {len(U_lt)}/{N}")
print(f"  margem exatamente {DELTA:.0f} LSB: {len(U_le) - len(U_lt)}")

fora = [i for i in ix_rede if i not in U_le]
print(f"\nconsistencia: flips fora de U (esperado 0): {len(fora)}")

pior = max(R, key=lambda r: r["delta_total_lsb"])
print("\npior caso de divergencia (Δ_total):")
print(linha(pior))
print(f"  em U? {pior['indice'] in U_le}")

print(f"\nconcordancia vs f32(dequant): {N-len(fl_rede)}/{N} | vs f32(mV): {N-len(fl_raw)}/{N}")

resumo = {
    "n": N, "delta_lsb": DELTA,
    "flips_rede": ix_rede, "flips_raw": ix_raw,
    "benignas_rede": sum(r["classe_esp32"] == r["rotulo"] for r in fl_rede),
    "prejudiciais_rede": sum(r["classe_f32_rede"] == r["rotulo"] for r in fl_rede),
    "benignas_raw": sum(r["classe_esp32"] == r["rotulo"] for r in fl_raw),
    "prejudiciais_raw": sum(r["classe_f32_raw"] == r["rotulo"] for r in fl_raw),
    "m_rede_min": float(m_rede.min()), "m_rede_mediana": float(np.median(m_rede)),
    "m_raw_min": float(m_raw.min()), "m_raw_mediana": float(np.median(m_raw)),
    "U_le_tamanho": len(U_le), "U_lt_tamanho": len(U_lt), "U_le_indices": U_le,
    "flips_fora_de_U": len(fora),
    "faixas_m_rede": {str(k): int((m_rede <= k).sum()) for k in (1.0, 2.0, 4.0, 5.48, 8.0)},
}
with open(base / "holdout_margem.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, indent=2)
print(f"\nArtefato: {base / 'holdout_margem.json'}")