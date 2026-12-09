#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnostico_perda.py - perda de acuracia v1->v2 e simbolos do firmware."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent

d = json.load(open(BASE / "comparacao_v1_v2.json", encoding="utf-8"))
a, b = d["registros"]["v1"][:600], d["registros"]["v2"][:600]

print("=== PERDIDOS (v1 acerta, v2 erra) ===")
n = 0
for x, y in zip(a, b):
    if x["cls"] == x["rot"] and y["cls"] != y["rot"]:
        n += 1
        print(f"  {y['nome']:14s} rot={y['rot']}  q {x['q']:4d} -> {y['q']:4d}"
              f"   d {x['d']:.3f} -> {y['d']:.3f}")
print(f"  total: {n}")

print("\n=== GANHOS (v1 erra, v2 acerta) ===")
n = 0
for x, y in zip(a, b):
    if x["cls"] != x["rot"] and y["cls"] == y["rot"]:
        n += 1
        print(f"  {y['nome']:14s} rot={y['rot']}  q {x['q']:4d} -> {y['q']:4d}")
print(f"  total: {n}")

print("\n=== EMPATES EM v1 (q == 0) ===")
for x, y in zip(a, b):
    if x["q"] == 0:
        print(f"  {x['nome']:14s} rot={x['rot']}  q_v1=0  q_v2={y['q']:4d}"
              f"  classe {x['cls']} -> {y['cls']}")

print("\n=== MAIORES AUMENTOS DE DELTA ===")
dif = sorted(zip(a, b), key=lambda t: t[1]["d"] - t[0]["d"], reverse=True)[:5]
for x, y in dif:
    print(f"  {y['nome']:14s} d {x['d']:.3f} -> {y['d']:.3f}"
          f"  (+{y['d']-x['d']:.3f})")

print("\n" + "=" * 60)
print("=== FIRMWARE: cabecalhos de modelo ===")
pula = {".pio", ".git", "__pycache__"}
heads = [p for p in RAIZ.rglob("*.h")
         if "model" in p.name.lower() and not (set(p.parts) & pula)]
for p in heads:
    print(f"\n  {p}  ({p.stat().st_size} B)")
    ls = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in ls[:6]:
        print(f"    | {ln[:100]}")
    print("    | ...")
    for ln in ls[-4:]:
        print(f"    | {ln[:100]}")

print("\n=== FIRMWARE: referencias ao simbolo ===")
fontes = [p for p in RAIZ.rglob("*")
          if p.suffix in (".cpp", ".ino", ".c", ".h")
          and not (set(p.parts) & pula) and p not in heads]
for p in fontes:
    for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        low = ln.lower()
        if "model_data" in low or "g_model" in low or "model_len" in low or "arena" in low:
            print(f"  {p.name}:{i}: {ln.strip()[:96]}")