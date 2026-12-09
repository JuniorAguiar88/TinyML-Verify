#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gerar_model_data_v2.py - substitui model_data.h pelo artefato v2, com backup."""
import re, hashlib, shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
ALVO = BASE / "hil_infer" / "include" / "model_data.h"
V2 = BASE / "modelo_cardiaco_int8_v2.tflite"
BAK = BASE / "model_data_v1_backup.h"

src = ALVO.read_text(encoding="utf-8")
if not BAK.exists():
    shutil.copy2(ALVO, BAK)
    print(f"backup do v1 em {BAK}")

b = V2.read_bytes()
sha = hashlib.sha256(b).hexdigest()
assert len(b) == 11408, f"tamanho inesperado: {len(b)}"
assert sha.startswith("84cb13a4"), f"hash inesperado: {sha}"

linhas = src.splitlines()
decl = next(l for l in linhas if re.search(r"model_data\s*\[", l) and "=" in l)
lend = next(l for l in linhas if "model_data_len" in l and "=" in l)
lend_novo = re.sub(r"=\s*\d+", f"= {len(b)}", lend)
print(f"declaracao preservada: {decl.strip()}")
print(f"comprimento: {lend.strip()}  ->  {lend_novo.strip()}")

out = ["// Gerado automaticamente por gerar_model_data_v2.py",
       f"// Arquivo: modelo_cardiaco_int8_v2.tflite ({len(b)} bytes)",
       f"// SHA-256: {sha}",
       "// CEGIS iteracao 1: calibração = X_train[:100] + x* (degrau de 2 mV)",
       "#ifndef MODEL_DATA_H", "#define MODEL_DATA_H",
       "#include <stdint.h>", decl]
for i in range(0, len(b), 12):
    out.append("    " + ", ".join(f"0x{v:02x}" for v in b[i:i+12]) + ",")
out += ["};", lend_novo, "#endif // MODEL_DATA_H"]
ALVO.write_text("\n".join(out) + "\n", encoding="utf-8")
(BASE / "model_data_v2_registro.h").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"\ngravado em {ALVO}")
print(f"registro em {BASE/'model_data_v2_registro.h'}")