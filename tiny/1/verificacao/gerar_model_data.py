# gerar_model_data.py
# Converte modelo_cardiaco_int8.tflite em model_data.h para o ESP32

import hashlib

SRC = r"E:\Sistemas de Verificação\Seminário\tiny\1\modelo_cardiaco_int8.tflite"
DST = r"E:\Sistemas de Verificação\Seminário\tiny\1\verificacao\model_data.h"

data = open(SRC, "rb").read()
sha = hashlib.sha256(data).hexdigest()

lines = []
lines.append("// Gerado automaticamente por gerar_model_data.py")
lines.append(f"// Arquivo: modelo_cardiaco_int8.tflite ({len(data)} bytes)")
lines.append(f"// SHA-256: {sha}")
lines.append("#ifndef MODEL_DATA_H")
lines.append("#define MODEL_DATA_H")
lines.append("#include <stdint.h>")
lines.append(f"const unsigned int model_data_len = {len(data)};")
lines.append("alignas(16) const unsigned char model_data[] = {")

for i in range(0, len(data), 12):
    chunk = data[i:i+12]
    hex_vals = ", ".join(f"0x{b:02x}" for b in chunk)
    lines.append(f"    {hex_vals},")

lines.append("};")
lines.append("#endif // MODEL_DATA_H")

with open(DST, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"OK: {len(data)} bytes -> {DST}")
print(f"SHA-256: {sha}")