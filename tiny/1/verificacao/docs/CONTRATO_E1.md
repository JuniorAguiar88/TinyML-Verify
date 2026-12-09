# CONTRATO E1 — TinyML-Verify Parte II
Autor: Jose Wilson Aguiar Júnior · UFAM

## 1. Identidade do artefato
arquivo    : modelo_cardiaco_int8.tflite
bytes      : 11328  (11,0625 KiB)
sha256     : a09bca3725c998697cb5498973bde0f62f7f0980c2523db5952a87c6ab5027be
versao     : 3 · subgrafo main · 18 tensores
ambiguos   : 3 tensores [1] INT32 (arith.constant, arith.constant1, output/BiasAdd)

## 2. Contrato de entrada e saída (medido, nao presumido)
s_in   = 0x3cfcfcfd  = 0x1.f9f9fap-6f  = 0.030882352963089943
zp_in  = -128
s_out  = 0x3b800000  = 0x1p-8f        = 0.00390625  (= 2^-8, exato)
zp_out = -128
shape da entrada: [1, 187, 1]  (rank 3, 187 elementos)

x_deq  = (x_q + 128) * s_in
p_int8 = (q + 128) / 256
faixa de calibração da entrada: [0, 7.875] mV

## 3. Regra de decisão
q > 0  → classe 1
q <= 0 → classe 0     (equivale a p > 0,5 do Keras)

## 4. Propriedade alvo
P4: |p_f32(x_deq) - p_int8(x_q)| <= delta
delta = 8/256 = 0.03125   (8 LSB da saída)

## 5. Certificado de P1 derivado do artefato
Termo real do acumulador: w_q * (x_q - zp_in), com (x_q + 128) em [0,255]

camada    max|w|  max|b|  termos   limite      %INT32_MAX   folga
1           127    1663     187    6057658       0.282%      354x
2           127     685      32    1037005       0.048%     2071x
saida       127     459      16     518619       0.024%     4141x

INT32_MAX = 2147483647

## 6. Registros virgens (fonte de x* para a E4)
Usados (23): 108 109 111 112 113 114 115 116 117 121 122 123 124
             220 221 222 223 228 230 231 232 233 234
Virgens (25): 100 101 102 103 104 105 106 107 118 119
              200 201 202 203 205 207 208 209 210 212 213 214 215 217 219

marcapasso : 102, 104, 107, 217
flutter    : 207
fibrilacao : 201, 202, 219
PVC virgem : 200, 208, 213, 215

## 7. Limitações registradas
- X_train atinge 7,940 mV, acima do teto de calibração 7,875 mV: saturação em 127.
- X_test atinge 7,845 mV: não satura.
- Códigos -128..-80 nunca ocorrem em ECG real (piso de X_train mapeia em -79).
- O certificado usa max|w| medido; não é o teto genérico 128 do tipo.
- Nenhum dado de X_test entra em calibração ou busca de contraexemplo.