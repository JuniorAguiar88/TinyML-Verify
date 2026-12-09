#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""emitir_harness_fiel.py - emite harness ANSI-C com a aritmetica exata do artefato."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
P = json.load(open(BASE / "requant_params.json", encoding="utf-8"))
XS = json.load(open(BASE / "x_star_clinico.json", encoding="utf-8"))
L1, L2, L3 = P["camadas"]
NIN = L1["n_in"]
LUT = P["logistic"]["lut"]
REF = round(XS["p_f32_rede"] * 65536 - 32768)   # q_ref em unidades de 1/256 LSB
DELTA = 8 * 256


def arr(nome, tipo, vals, n=16):
    ls = ["  " + ", ".join(str(int(v)) for v in vals[i:i + n]) + ","
          for i in range(0, len(vals), n)]
    return f"static const {tipo} {nome}[{len(vals)}] = {{\n" + "\n".join(ls) + "\n};\n\n"


c = ['/* harness_p4_fiel.c -- gerado automaticamente, nao editar a mao.',
     ' * Aritmetica extraida de modelo_cardiaco_int8.tflite',
     ' *   SHA-256 a09bca3725c998697cb5498973bde0f62f7f0980c2523db5952a87c6ab5027be',
     ' * Referencia inteira validada bit-exata contra ESP32 em 719 inferencias.',
     f' * x* = OOD v2 indice {XS["indice"]}, {XS["meta"]}',
     f' *   dispositivo q={XS["q_esp32"]}, p_f32_rede={XS["p_f32_rede"]:.9f},',
     f' *   delta_rede medido={XS["delta_rede_lsb"]:.6f} LSB, delta=8 LSB.',
     ' * P1 verificada por --overflow-check; P2 e P4 por assercao. */',
     '#include <stdint.h>', '#include <assert.h>',
     '#ifdef NATIVE', '#include <stdio.h>', '#endif', '',
     f'#define NIN {NIN}', f'#define H1 {L1["n_out"]}', f'#define H2 {L2["n_out"]}', '',
     f'#define ZP1 ({L1["in_zp"]})', f'#define OZP1 ({L1["out_zp"]})',
     f'#define AMIN1 ({L1["act_min"]})',
     f'#define ZP2 ({L2["in_zp"]})', f'#define OZP2 ({L2["out_zp"]})',
     f'#define AMIN2 ({L2["act_min"]})',
     f'#define ZP3 ({L3["in_zp"]})', f'#define OZP3 ({L3["out_zp"]})',
     f'#define AMIN3 ({L3["act_min"]})', '',
     f'#define LUT_MIN ({min(LUT)})', f'#define LUT_MAX ({max(LUT)})',
     f'#define REF_SCALED {REF}', f'#define DELTA_SCALED {DELTA}', '']

for k, L in (("1", L1), ("2", L2), ("3", L3)):
    c.append(arr(f"W{k}", "int8_t", L["w"]))
    c.append(arr(f"B{k}", "int32_t", L["b"]))
    c.append(arr(f"M{k}", "int32_t", L["mult"]))
    c.append(arr(f"S{k}", "int32_t", L["shift"]))
c.append(arr("LUT", "int8_t", LUT))
c.append(arr("X_STAR", "int8_t", XS["x_int8"]))

c.append(r'''
static int32_t srdhm(int32_t a, int32_t b) {
  int64_t ab, nudge;
  if (a == (-2147483647 - 1) && b == (-2147483647 - 1)) return 2147483647;
  ab = (int64_t)a * (int64_t)b;
  nudge = (ab >= 0) ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) >> 31);
}

static int32_t rdbypot(int32_t x, int32_t e) {
  int32_t mask, rem, thr;
  if (e == 0) return x;
  mask = (1 << e) - 1;
  rem = x & mask;
  thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + (rem > thr ? 1 : 0);
}

static int32_t mbqm(int32_t x, int32_t m, int32_t s) {
  int32_t left = (s > 0) ? s : 0;
  int32_t right = (s < 0) ? -s : 0;
  return rdbypot(srdhm(x * (1 << left), m), right);
}

static int8_t forward(const int8_t *x, int32_t *maxacc, int32_t *nclip) {
  int8_t h1[H1], h2[H2], o;
  int32_t acc, r, a;
  int i, j;
  maxacc[0] = maxacc[1] = maxacc[2] = 0;
  nclip[0] = nclip[1] = nclip[2] = 0;

  for (j = 0; j < H1; ++j) {
    acc = B1[j];
    for (i = 0; i < NIN; ++i)
      acc += (int32_t)W1[j * NIN + i] * ((int32_t)x[i] - ZP1);
    a = (acc < 0) ? -acc : acc;
    if (a > maxacc[0]) maxacc[0] = a;
    r = mbqm(acc, M1[j], S1[j]) + OZP1;
    if (r < AMIN1) { r = AMIN1; nclip[0]++; }
    if (r > 127)   { r = 127;   nclip[0]++; }
    h1[j] = (int8_t)r;
  }
  for (j = 0; j < H2; ++j) {
    acc = B2[j];
    for (i = 0; i < H1; ++i)
      acc += (int32_t)W2[j * H1 + i] * ((int32_t)h1[i] - ZP2);
    a = (acc < 0) ? -acc : acc;
    if (a > maxacc[1]) maxacc[1] = a;
    r = mbqm(acc, M2[j], S2[j]) + OZP2;
    if (r < AMIN2) { r = AMIN2; nclip[1]++; }
    if (r > 127)   { r = 127;   nclip[1]++; }
    h2[j] = (int8_t)r;
  }
  acc = B3[0];
  for (i = 0; i < H2; ++i)
    acc += (int32_t)W3[i] * ((int32_t)h2[i] - ZP3);
  a = (acc < 0) ? -acc : acc;
  if (a > maxacc[2]) maxacc[2] = a;
  r = mbqm(acc, M3[0], S3[0]) + OZP3;
  if (r < AMIN3) { r = AMIN3; nclip[2]++; }
  if (r > 127)   { r = 127;   nclip[2]++; }
  o = (int8_t)r;
  return LUT[(int)o + 128];
}

int main(void) {
  int32_t maxacc[3], nclip[3], d;
  int8_t q = forward(X_STAR, maxacc, nclip);
#ifdef NATIVE
  printf("q=%d  logit_acc=%ld  clip=%ld/%ld/%ld  maxacc=%ld/%ld/%ld\n",
         (int)q, (long)maxacc[2], (long)nclip[0], (long)nclip[1],
         (long)nclip[2], (long)maxacc[0], (long)maxacc[1], (long)maxacc[2]);
  printf("delta_scaled=%ld  limite=%ld\n",
         (long)(((int32_t)q * 256 - REF_SCALED) < 0
                ? -((int32_t)q * 256 - REF_SCALED)
                : ((int32_t)q * 256 - REF_SCALED)), (long)DELTA_SCALED);
#endif
  /* P2: alcance efetivo da saida, reconstruido da LUT do artefato */
  assert(q >= LUT_MIN && q <= LUT_MAX);
  /* P4: invariancia de quantizacao, delta = 8 LSB */
  d = (int32_t)q * 256 - REF_SCALED;
  if (d < 0) d = -d;
  assert(d <= DELTA_SCALED);
  return 0;
}
''')

out = BASE / "harness_p4_fiel.c"
out.write_text("\n".join(c), encoding="utf-8")
print(f"Gerado {out}")
print(f"  REF_SCALED={REF}  DELTA_SCALED={DELTA}  q_esperado={XS['q_esp32']}")
print(f"  |q*256 - REF| = {abs(XS['q_esp32']*256 - REF)}  (> {DELTA} => P4 violada)")
print(f"  LUT_MIN={min(LUT)}  LUT_MAX={max(LUT)}")