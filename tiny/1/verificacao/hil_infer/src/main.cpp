// hil_infer — Firmware de inferência INT8 com TFLite Micro
// Protocolo: PC envia 'V' + 187 bytes INT8 → ESP32 responde linha de texto
#include <Arduino.h>
#include "model_data.h"

#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

// Arena de tensores — estática, sem heap
constexpr int kArenaSize = 4096;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static const tflite::Model* model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

void setup() {
  Serial.begin(115200);
  delay(300);

  // Carregar modelo
  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: schema version mismatch");
    while (true) delay(1000);
  }

  // Registrar os operadores usados pela rede
  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddLogistic();
  resolver.AddShape();
  resolver.AddStridedSlice();
  resolver.AddPack();

  // Criar interpretador
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;

  // Alocar tensores
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed");
    while (true) delay(1000);
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  Serial.print("READY model=");
  Serial.print(model_data_len);
  Serial.print(" arena_used=");
  Serial.print(interpreter->arena_used_bytes());
  Serial.print(" input_shape=[");
  for (int i = 0; i < input_tensor->dims->size; i++) {
    if (i > 0) Serial.print(",");
    Serial.print(input_tensor->dims->data[i]);
  }
  Serial.println("]");
}

void loop() {
  // Esperar o byte de start 'V'
  if (!Serial.available()) return;
  int start = Serial.read();
  if (start != 'V') return;  // ignora bytes espúrios

  // Ler 187 bytes INT8
  int8_t buf[187];
  int received = 0;
  uint32_t t_wait = millis();
  while (received < 187 && (millis() - t_wait) < 2000) {
    if (Serial.available()) {
      buf[received++] = (int8_t)Serial.read();
    }
  }

  if (received != 187) {
    Serial.print("ERROR: expected 187 bytes, got ");
    Serial.println(received);
    return;
  }

  // Copiar para o tensor de entrada
  memcpy(input_tensor->data.int8, buf, 187);

  // Executar inferência
  uint32_t t0 = micros();
  TfLiteStatus status = interpreter->Invoke();
  uint32_t t1 = micros();

  if (status != kTfLiteOk) {
    Serial.println("ERROR: Invoke failed");
    return;
  }

  // Ler saída
  int8_t q = output_tensor->data.int8[0];
  uint32_t us = t1 - t0;

  // Responder
  Serial.print("q:");
  Serial.print(q);
  Serial.print(" us:");
  Serial.println(us);
}