#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""preparar_github.py - monta a pasta tinyml-verify para upload no GitHub."""
import shutil, zipfile
from pathlib import Path

ORIGEM = Path(r"E:\sistemas_de_verificacao\seminario\tiny\1")
VERIF = ORIGEM / "verificacao"
DEST = Path.home() / "Desktop" / "tinyml-verify"
PROCURA = (ORIGEM, VERIF, Path.home() / "Downloads", Path.home() / "Desktop")

def ultimo(padrao):
    cands = [p for d in PROCURA for p in d.glob(padrao) if p.is_file()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None

if DEST.exists():
    shutil.rmtree(DEST)
for sub in ["artigo", "artefatos", "dataset", "firmware/src", "firmware/include",
            "verificacao/scripts", "verificacao/harness", "verificacao/params",
            "verificacao/logs", "verificacao/apresentacao"]:
    (DEST / sub).mkdir(parents=True, exist_ok=True)

copiados, faltas = [], []
def copiar(src, dst_dir, nome=None):
    if src is None or not Path(src).exists():
        faltas.append(f"{dst_dir}/{nome or src}"); return
    src = Path(src)
    dst = DEST / dst_dir / (nome or src.name)
    shutil.copy2(src, dst)
    copiados.append((str(dst.relative_to(DEST)), src.stat().st_size))

# --- artigo, anexo e apresentacao (wildcards ASCII evitam o nome com travessao) ---
copiar(ultimo("Artigo_EvandroSalvador_e_Jose_Wilson*.pdf"), "artigo", "Artigo_TinyML-Verify_v16.pdf")
copiar(ultimo("ANEXO*.pdf"), "artigo", "Anexo_A_Logs_ESBMC.pdf")
copiar(ultimo("*apresentacao*.html"), "verificacao/apresentacao")

# --- artefatos ---
copiar(ORIGEM / "modelo_cardiaco_float32.h5", "artefatos")
copiar(ORIGEM / "modelo_cardiaco_int8.tflite", "artefatos")
copiar(ultimo("modelo_cardiaco_int8_v2.tflite"), "artefatos")

# --- dataset ---
for p in sorted((ORIGEM / "dataset").glob("*.npy")):
    copiar(p, "dataset")

# --- firmware (sem .pio) ---
copiar(VERIF / "hil_infer" / "platformio.ini", "firmware")
copiar(VERIF / "hil_infer" / "src" / "main.cpp", "firmware/src")
copiar(VERIF / "hil_infer" / "include" / "model_data.h", "firmware/include")

# --- scripts, harness e parametros ---
for p in sorted(VERIF.glob("*.py")):
    copiar(p, "verificacao/scripts")
for n in ("harness_p4_fiel.c", "harness_p4_fiel_v2.c"):
    copiar(VERIF / n, "verificacao/harness")
for p in sorted(VERIF.glob("*.json")):
    copiar(p, "verificacao/params")

# --- logs do ESBMC comprimidos ---
for p in sorted(VERIF.glob("*.log")):
    z = DEST / "verificacao" / "logs" / (p.stem + ".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zc:
        zc.write(p, arcname=p.name)
    copiados.append((str(z.relative_to(DEST)), z.stat().st_size))

README = r"""# TinyML-Verify

Verificação formal de modelos quantizados em **TensorFlow Lite Micro** usando BMC,
k-indução e CEGIS com hardware no laço, integrando o **ESBMC** ao fluxo de
implantação em microcontroladores.

> *Diagnosticar por evidência, não por suposição.*

## Autores

- **Jose Wilson Aguiar Júnior** — Faculdade de Engenharia Elétrica e Computação, UFAM
- **Evandro Salvador Marinho da Silva** — Faculdade de Engenharia Elétrica e Computação, UFAM

## Resumo do trabalho

Este repositório acompanha o artigo *TinyML-Verify — Verificação Formal de Modelos
Quantizados em TensorFlow Lite Micro*. Sobre uma MLP quantizada em INT8 para
detecção de arritmias no MIT-BIH Arrhythmia Database, o trabalho demonstra que:

1. A verificação formal **monolítica** é intratável (timeouts em Bitwuzla, Boolector e Z3);
2. **Decomposição composicional** por neurônio + **certificados analíticos** tornam
   P1 (overflow) e P2 (limites de saída) demonstráveis: 24 propriedades na saída,
   23 × 16 na camada 2, sob domínio INT8 completo;
3. Um contraexemplo clínico (degrau de 2 mV) viola P4 por 12,08 LSB, confirmado
   formalmente pelo ESBMC (122/123 propriedades no mesmo ponto);
4. A **iteração 1 do CEGIS** reduz o desvio para **1,08 LSB**, preserva zero violações
   no hold-out de 600 batimentos e é formalmente fechada: `VERIFICATION SUCCESSFUL`,
   123/123 propriedades.

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| `artigo/` | PDF do artigo (v16) e Anexo A com os logs do ESBMC |
| `artefatos/` | Modelos congelados: `.h5` float32, `.tflite` v1 e v2 |
| `dataset/` | Janelas de ECG em `.npy` (derivadas do MIT-BIH) |
| `firmware/` | Projeto PlatformIO para ESP32 com TFLite Micro |
| `verificacao/scripts/` | Pipeline de extração, comparação e diagnóstico |
| `verificacao/harness/` | Harnesses ANSI-C verificáveis (v1 e v2) |
| `verificacao/params/` | Parâmetros de requantização e resultados (JSON) |
| `verificacao/logs/` | Logs do ESBMC (comprimidos em `.zip`) |
| `verificacao/apresentacao/` | Bancada HTML da apresentação |

## Integridade dos artefatos (SHA-256)

| Arquivo | Hash |
|---|---|
| `modelo_cardiaco_float32.h5` | `b3249f318181dabf727d32b33964efbab722f4d2428e7bea50128c3647fdac22` |
| `modelo_cardiaco_int8.tflite` (v1) | `a09bca3725c998697cb5498973bde0f62f7f0980c2523db5952a87c6ab5027be` |
| `modelo_cardiaco_int8_v2.tflite` (v2) | `84cb13a40b06a6e3a062e51607b9ad8ec821607601fe6f6fa0d82f893f7ebc61` |

## Reprodução resumida

```bash
# 1. Extrair parâmetros do artefato
python verificacao/scripts/extrair_requant.py artefatos/modelo_cardiaco_int8.tflite

# 2. Comparar v1 x v2 por simulação inteira
python verificacao/scripts/comparar_v1_v2.py

# 3. Gerar harness v2 a partir do v1
python verificacao/scripts/gerar_harness_v2.py

# 4. Verificação formal (WSL, ESBMC 8.5.0)
esbmc verificacao/harness/harness_p4_fiel_v2.c \
      --unwind 190 --no-unwinding-assertions \
      --overflow-check --multi-property