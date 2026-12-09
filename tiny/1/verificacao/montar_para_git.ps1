# montar_para_git.ps1
$origem = "E:\sistemas_de_verificacao\seminario\tiny\1"
$dest = "$origem\repo_git"
$verif = "$origem\verificacao"

# Cria estrutura
foreach ($p in @("artigo","artefatos","dataset","firmware\src","firmware\include",
                 "verificacao\scripts","verificacao\harness","verificacao\params",
                 "verificacao\logs","verificacao\apresentacao")) {
    New-Item -ItemType Directory -Force -Path "$dest\$p" | Out-Null
}

# Artigo e anexos
Get-ChildItem "$origem\Artigo_*16.pdf" -ErrorAction SilentlyContinue | Copy-Item -Destination "$dest\artigo\Artigo_TinyML-Verify_v16.pdf"
Get-ChildItem "$origem\ANEXO*.pdf" -ErrorAction SilentlyContinue | Copy-Item -Destination "$dest\artigo\Anexo_A_Logs_ESBMC.pdf"

# Apresentacao
Get-ChildItem "$origem\*apresentacao*.html" -ErrorAction SilentlyContinue | Copy-Item -Destination "$dest\verificacao\apresentacao\"

# Artefatos
Copy-Item "$origem\modelo_cardiaco_float32.h5" "$dest\artefatos\" -ErrorAction SilentlyContinue
Copy-Item "$origem\modelo_cardiaco_int8.tflite" "$dest\artefatos\" -ErrorAction SilentlyContinue
Copy-Item "$verif\modelo_cardiaco_int8_v2.tflite" "$dest\artefatos\" -ErrorAction SilentlyContinue

# Dataset
Copy-Item "$origem\dataset\*.npy" "$dest\dataset\" -ErrorAction SilentlyContinue

# Firmware (sem .pio)
Copy-Item "$verif\hil_infer\platformio.ini" "$dest\firmware\" -ErrorAction SilentlyContinue
Copy-Item "$verif\hil_infer\src\main.cpp" "$dest\firmware\src\" -ErrorAction SilentlyContinue
Copy-Item "$verif\hil_infer\include\model_data.h" "$dest\firmware\include\" -ErrorAction SilentlyContinue

# Scripts
Copy-Item "$verif\*.py" "$dest\verificacao\scripts\" -ErrorAction SilentlyContinue

# Harness
Copy-Item "$verif\harness_p4_fiel.c" "$dest\verificacao\harness\" -ErrorAction SilentlyContinue
Copy-Item "$verif\harness_p4_fiel_v2.c" "$dest\verificacao\harness\" -ErrorAction SilentlyContinue

# Parametros JSON
Copy-Item "$verif\*.json" "$dest\verificacao\params\" -ErrorAction SilentlyContinue

# Logs comprimidos
Get-ChildItem "$verif\*.log" -ErrorAction SilentlyContinue | ForEach-Object {
    Compress-Archive -Path $_.FullName -DestinationPath "$dest\verificacao\logs\$($_.BaseName).zip" -Force
}

Write-Host "Estrutura montada em $dest" -ForegroundColor Green
Get-ChildItem $dest -Recurse -File | Select-Object FullName, Length