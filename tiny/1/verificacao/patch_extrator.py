from pathlib import Path

p = Path(__file__).resolve().parent / "extrair_requant.py"
s = p.read_text(encoding="utf-8")

a = 'SRC = BASE.parent / "modelo_cardiaco_int8.tflite"'
b = ('import sys\n'
     'SRC = Path(sys.argv[1]) if len(sys.argv) > 1 '
     'else BASE.parent / "modelo_cardiaco_int8.tflite"')

c = 'with open(BASE/"requant_params.json","w",encoding="utf-8") as f:'
d = ('nome = "requant_params_v2.json" if len(sys.argv) > 1 else "requant_params.json"\n'
     '    with open(BASE/nome,"w",encoding="utf-8") as f:')

if b in s:
    print("patch ja aplicado, nada a fazer")
else:
    assert a in s, "linha SRC nao encontrada, me avise"
    assert c in s, "linha de gravacao nao encontrada, me avise"
    s = s.replace(a, b).replace(c, d)
    s = s.replace("{BASE/'requant_params.json'}", "{BASE/nome}")
    p.write_text(s, encoding="utf-8")
    print("patch aplicado")

for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
    if "sys.argv" in ln or "nome =" in ln or "BASE/nome" in ln:
        print(f"  {i}: {ln}")