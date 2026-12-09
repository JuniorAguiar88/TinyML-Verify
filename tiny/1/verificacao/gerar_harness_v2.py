#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gerar_harness_v2.py - gera harness_p4_fiel_v2.c a partir do v1 + params v2."""
import json, re
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / "harness_p4_fiel.c"
P2 = json.load(open(BASE / "requant_params_v2.json", encoding="utf-8"))

src = SRC.read_text(encoding="utf-8")

# Extrair os novos valores
c1, c2, c3 = P2["camadas"]
M1_novo, S1_novo = c1["mult"], c1["shift"]
M2_novo, S2_novo = c2["mult"], c2["shift"]
M3_novo, S3_novo = c3["mult"], c3["shift"]
B2_novo = c2["b"]
B3_novo = c3["b"]

print("=== CONFERENCIA DOS NOVOS VALORES ===")
print(f"M1[0:3] = {M1_novo[:3]}")
print(f"S1[0:3] = {S1_novo[:3]}")
print(f"M2[0:3] = {M2_novo[:3]}")
print(f"S2[0:3] = {S2_novo[:3]}")
print(f"M3[0]   = {M3_novo[0]}")
print(f"S3[0]   = {S3_novo[0]}")
print(f"B2[0:4] = {B2_novo[:4]}")
print(f"B3[0]   = {B3_novo[0]}")

# Esperado do log de extração:
# M1[0:3]=[1730591062, 1811960463, 1377636518] S1[0:3]=[-10, -10, -10]
# M2[0:3]=[2021064592, 1212095365, 1524328078] S2[0:3]=[-7, -7, -7]
# M3[0]=1253578333 S3[0]=-7
assert M1_novo[0] != 1079969480, "M1 ainda e v1!"
assert M3_novo[0] != 2073031557, "M3 ainda e v1!"
assert S3_novo[0] != -8, "S3 ainda e v1!"

def fmt_int32_list(vals, per_line=16):
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = vals[i:i+per_line]
        lines.append("  " + ", ".join(str(v) for v in chunk) + ",")
    return "\n".join(lines)

def replace_array(text, decl_pattern, new_body):
    """Substitui o corpo de um array static const int32_t."""
    pattern = re.compile(
        r"(static const int32_t " + decl_pattern + r"\s*=\s*\{)"
        r".*?"
        r"(\};)",
        re.DOTALL
    )
    match = pattern.search(text)
    assert match, f"Array {decl_pattern} nao encontrado"
    return text[:match.start()] + match.group(1) + "\n" + new_body + "\n" + match.group(2) + text[match.end():]

# Substituir os 8 arrays
src = replace_array(src, r"M1\[32\]", fmt_int32_list(M1_novo))
src = replace_array(src, r"S1\[32\]", fmt_int32_list(S1_novo))
src = replace_array(src, r"B2\[16\]", fmt_int32_list(B2_novo))
src = replace_array(src, r"M2\[16\]", fmt_int32_list(M2_novo))
src = replace_array(src, r"S2\[16\]", fmt_int32_list(S2_novo))
src = replace_array(src, r"B3\[1\]", fmt_int32_list(B3_novo))
src = replace_array(src, r"M3\[1\]", fmt_int32_list(M3_novo))
src = replace_array(src, r"S3\[1\]", fmt_int32_list(S3_novo))

# Atualizar o cabeçalho
old_header = """/* harness_p4_fiel.c -- gerado automaticamente, nao editar a mao.
 * Aritmetica extraida de modelo_cardiaco_int8.tflite
 *   SHA-256 a09bca3725c998697cb5498973bde0f62f7f0980c2523db5952a87c6ab5027be
 * Referencia inteira validada bit-exata contra ESP32 em 719 inferencias.
 * x* = OOD v2 indice 21, {'familia': 'dc', 'step_mV': 2.0, 'width': 187}
 *   dispositivo q=106, p_f32_rede=0.866878434,
 *   delta_rede medido=12.079121 LSB, delta=8 LSB.
 * P1 verificada por --overflow-check; P2 e P4 por assercao. */"""

new_header = """/* harness_p4_fiel_v2.c -- gerado automaticamente por gerar_harness_v2.py.
 * Aritmetica extraida de modelo_cardiaco_int8_v2.tflite (CEGIS iteracao 1)
 *   SHA-256 84cb13a40b06a6e3a062e51607b9ad8ec821607601fe6f6fa0d82f893f7ebc61
 * Calibracao = X_train[0:100] + x* (degrau de 2 mV).
 * Escalas alteradas: dense_1 0.051872->0.064741 (x1.248),
 *                    dense_2 0.035062->0.042405 (x1.209).
 * Referencia inteira validada contra ESP32 em 601/602 inferencias (v2).
 * x* = OOD v2 indice 21, {'familia': 'dc', 'step_mV': 2.0, 'width': 187}
 *   dispositivo q=95, p_f32_rede=0.866878434,
 *   delta_rede medido=1.079 LSB, delta=8 LSB.
 * P1 verificada por --overflow-check; P2 e P4 por assercao. */"""

assert old_header in src, "Cabecalho v1 nao encontrado"
src = src.replace(old_header, new_header)

# Gravar
DST = BASE / "harness_p4_fiel_v2.c"
DST.write_text(src, encoding="utf-8")
print(f"\nGerado: {DST} ({DST.stat().st_size} bytes)")

# Verificação rápida: contar os valores substituídos
for nome, esperado in (("M1", M1_novo[0]), ("S1", S1_novo[0]),
                       ("M2", M2_novo[0]), ("S2", S2_novo[0]),
                       ("M3", M3_novo[0]), ("S3", S3_novo[0]),
                       ("B2", B2_novo[0]), ("B3", B3_novo[0])):
    if str(esperado) in src:
        print(f"  {nome}[0] = {esperado}  OK")
    else:
        print(f"  {nome}[0] = {esperado}  FALHOU")