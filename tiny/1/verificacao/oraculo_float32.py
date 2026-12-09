#!/usr/bin/env python3
"""
Oráculo float32 + comparação com ESP32 real via serial.
Fase 4 da Parte II: caracterização da divergência P4.
"""

import json
import numpy as np
import serial
import time
from pathlib import Path

# === PARÂMETROS DE QUANTIZAÇÃO (do modelo_cardiaco_int8.tflite) ===
S_IN = 0.030882352963089943
ZP_IN = -128
S_OUT = 0.00390625  # 1/256
ZP_OUT = -128
DELTA_LIMITE = 8.0  # δ = 8 LSB (P4)

# === CONFIGURAÇÃO SERIAL ===
SERIAL_PORT = "COM8"
BAUD_RATE = 115200
TIMEOUT = 5.0  # Aumentado de 2.0 para 5.0

def load_weights(json_path):
    """Carrega pesos do arquivo JSON gerado pelo dump_pesos_h5.py"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    weights = {}
    for key in data:
        weights[key] = np.array(data[key]['data'], dtype=np.float32)
    
    return weights

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x))

def forward_float32(x_raw, weights):
    """Forward pass float32 (oráculo)"""
    x_q = np.array(x_raw, dtype=np.int8)
    x_deq = (x_q.astype(np.float32) - ZP_IN) * S_IN
    
    h1 = relu(np.dot(x_deq, weights['dense_1/kernel']) + weights['dense_1/bias'])
    h2 = relu(np.dot(h1, weights['dense_2/kernel']) + weights['dense_2/bias'])
    z = np.dot(h2, weights['output/kernel']) + weights['output/bias']
    p_float32 = sigmoid(z[0])
    
    return float(p_float32), {
        'x_deq': x_deq,
        'h1': h1,
        'h2': h2,
        'z': float(z[0]),
        'p_float32': float(p_float32)
    }

def quantize_output(p_float32):
    """Quantiza saída float32 para INT8"""
    q = int(round(p_float32 / S_OUT)) + ZP_OUT
    return max(-128, min(127, q))

def dequantize_output(q_int8):
    """Desquantiza saída INT8 para probabilidade"""
    return (q_int8 - ZP_OUT) * S_OUT

def send_to_esp32(ser, x_int8):
    """Envia vetor INT8 para o ESP32 e coleta a saída."""
    assert len(x_int8) == 187
    payload = b'V' + bytes(v & 0xFF for v in x_int8)
    ser.write(payload)
    
    # Aguarda resposta com timeout
    start_time = time.time()
    buffer = b""
    while time.time() - start_time < TIMEOUT:
        if ser.in_waiting > 0:
            buffer += ser.read(ser.in_waiting)
            if b'\n' in buffer:
                line = buffer.decode(errors='replace').strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].startswith('q:') and parts[1].startswith('us:'):
                        q = int(parts[0].split(':')[1])
                        us = int(parts[1].split(':')[1])
                        return q, us
        time.sleep(0.01)
    
    return None, None

def reset_esp32(ser):
    """Tenta resetar o ESP32 via DTR/RTS"""
    try:
        # Toggle DTR and RTS to trigger reset
        ser.dtr = False
        ser.rts = True
        time.sleep(0.1)
        ser.dtr = True
        ser.rts = False
        time.sleep(0.1)
        return True
    except Exception as e:
        print(f"  Aviso: não foi possível resetar automaticamente ({e})")
        return False

def wait_for_ready(ser, timeout=15.0):
    """Aguarda a mensagem READY do firmware com timeout estendido"""
    print("Aguardando firmware...")
    start_time = time.time()
    buffer = b""
    
    while time.time() - start_time < timeout:
        if ser.in_waiting > 0:
            buffer += ser.read(ser.in_waiting)
            # Tenta decodificar e procurar READY
            try:
                text = buffer.decode(errors='replace')
                if 'READY' in text:
                    # Extrai a linha com READY
                    lines = text.split('\n')
                    for line in lines:
                        if 'READY' in line:
                            print(f"  {line.strip()}")
                            # Limpa o buffer restante
                            if ser.in_waiting > 0:
                                ser.read(ser.in_waiting)
                            return True
            except:
                pass
        time.sleep(0.1)
    
    print("Timeout aguardando READY.")
    print("Tentando resetar o ESP32...")
    if reset_esp32(ser):
        print("  Reset enviado via DTR/RTS. Aguardando novamente...")
        time.sleep(2)
        # Tenta novamente após reset
        start_time = time.time()
        buffer = b""
        while time.time() - start_time < timeout:
            if ser.in_waiting > 0:
                buffer += ser.read(ser.in_waiting)
                try:
                    text = buffer.decode(errors='replace')
                    if 'READY' in text:
                        lines = text.split('\n')
                        for line in lines:
                            if 'READY' in line:
                                print(f"  {line.strip()}")
                                if ser.in_waiting > 0:
                                    ser.read(ser.in_waiting)
                                return True
                except:
                    pass
            time.sleep(0.1)
    
    print("\nO firmware não respondeu. Possíveis causas:")
    print("  1. O firmware hil_infer não está gravado no ESP32")
    print("  2. Outro programa está usando a porta COM8")
    print("  3. O ESP32 precisa de reset manual (botão EN)")
    print("\nSolução: Aperte o botão EN do ESP32 agora e aguarde 2 segundos.")
    return False

def generate_test_vectors(n_vectors=50, seed=42):
    """Gera vetores de teste para caracterização"""
    np.random.seed(seed)
    vectors = []
    
    # 20% zeros
    for i in range(n_vectors // 5):
        vectors.append(('zeros', i, [0] * 187))
    
    # 20% aleatórios uniformes
    for i in range(n_vectors // 5):
        v = np.random.randint(-128, 128, size=187, dtype=np.int8).tolist()
        vectors.append(('random', i, v))
    
    # 20% senoidais
    for i in range(n_vectors // 5):
        t = np.linspace(0, 4*np.pi, 187)
        freq = np.random.uniform(0.5, 2.0)
        amp = np.random.uniform(30, 100)
        offset = np.random.uniform(-20, 20)
        v_float = amp * np.sin(freq * t) + offset
        v = np.clip(v_float, -128, 127).astype(np.int8).tolist()
        vectors.append(('sinusoidal', i, v))
    
    # 20% extremos
    patterns = [
        ('all_max', [127] * 187),
        ('all_min', [-128] * 187),
        ('alternating', [127 if i%2==0 else -128 for i in range(187)]),
    ]
    for i in range(n_vectors // 5):
        name, v = patterns[i % len(patterns)]
        vectors.append((name, i, v))
    
    # 20% borda (valores próximos de ±64, região crítica)
    for i in range(n_vectors // 5):
        v = np.random.randint(-70, 70, size=187, dtype=np.int8).tolist()
        vectors.append(('border', i, v))
    
    return vectors[:n_vectors]

def characterize_with_esp32(weights, serial_port=SERIAL_PORT, n_vectors=50):
    """Caracterização real: oráculo float32 vs ESP32 INT8."""
    print(f"Abrindo porta serial {serial_port}...")
    try:
        ser = serial.Serial(serial_port, BAUD_RATE, timeout=TIMEOUT)
        time.sleep(2)  # Aguarda inicialização da porta
    except serial.SerialException as e:
        print(f"ERRO ao abrir porta serial: {e}")
        print("Verifique se o monitor serial do VS Code/PlatformIO está FECHADO.")
        return []
    
    if not wait_for_ready(ser):
        ser.close()
        return []
    
    vectors = generate_test_vectors(n_vectors)
    results = []
    
    print(f"\nCaracterizando {n_vectors} vetores...")
    for vec_type, idx, x_raw in vectors:
        # Oráculo float32
        p_float32, _ = forward_float32(x_raw, weights)
        q_oracle = quantize_output(p_float32)
        
        # ESP32 real
        q_esp32, latency_us = send_to_esp32(ser, x_raw)
        if q_esp32 is None:
            print(f"  ERRO: {vec_type}[{idx}] sem resposta")
            continue
        
        # Divergências
        p_esp32 = dequantize_output(q_esp32)
        delta_q = abs(q_esp32 - q_oracle)
        delta_p = abs(p_esp32 - p_float32)
        delta_lsb = delta_p / S_OUT
        
        # Troca de classe?
        class_esp32 = 1 if q_esp32 > 0 else 0
        class_oracle = 1 if q_oracle > 0 else 0
        class_float32 = 1 if p_float32 > 0.5 else 0
        class_flip = (class_esp32 != class_float32)
        
        results.append({
            'vector_type': str(vec_type),
            'vector_index': int(idx),
            'x_raw': x_raw,
            'q_oracle': int(q_oracle),
            'q_esp32': int(q_esp32),
            'p_float32': float(p_float32),
            'p_esp32': float(p_esp32),
            'delta_q': int(delta_q),
            'delta_p': float(delta_p),
            'delta_lsb': float(delta_lsb),
            'latency_us': int(latency_us),
            'class_esp32': int(class_esp32),
            'class_oracle': int(class_oracle),
            'class_float32': int(class_float32),
            'class_flip': bool(class_flip),
            'p4_holds': delta_lsb <= DELTA_LIMITE
        })
        
        if len(results) % 10 == 0:
            print(f"  Processados {len(results)}/{n_vectors}")
    
    ser.close()
    return results

def generate_report(results, output_path):
    """Gera relatório de caracterização em JSON e CSV"""
    
    delta_lsb_values = [float(r['delta_lsb']) for r in results]
    latencies = [int(r['latency_us']) for r in results]
    p4_violations = [r for r in results if not r['p4_holds']]
    class_flips = [r for r in results if r['class_flip']]
    
    stats = {
        'total_vectors': int(len(results)),
        'delta_lsb_mean': float(np.mean(delta_lsb_values)),
        'delta_lsb_max': float(np.max(delta_lsb_values)),
        'delta_lsb_std': float(np.std(delta_lsb_values)),
        'latency_us_mean': float(np.mean(latencies)),
        'latency_us_max': int(np.max(latencies)),
        'latency_us_min': int(np.min(latencies)),
        'p4_violations': int(len(p4_violations)),
        'p4_violation_rate': float(len(p4_violations) / len(results)),
        'class_flips': int(len(class_flips)),
        'class_flip_rate': float(len(class_flips) / len(results))
    }
    
    report = {
        'statistics': stats,
        'p4_threshold': DELTA_LIMITE,
        'counterexample_candidates': p4_violations,
        'results': results
    }
    
    # Salva JSON completo
    json_path = output_path.with_suffix('.json')
    print(f"Salvando JSON: {json_path}")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, 
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("  ✓ JSON salvo com sucesso")
    
    # Salva CSV resumido
    csv_path = output_path.with_suffix('.csv')
    print(f"Salvando CSV: {csv_path}")
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('vector_type,vector_index,q_oracle,q_esp32,p_float32,p_esp32,delta_lsb,latency_us,class_flip,p4_holds\n')
        for r in results:
            f.write(f"{r['vector_type']},{r['vector_index']},{r['q_oracle']},{r['q_esp32']},"
                    f"{r['p_float32']:.6f},{r['p_esp32']:.6f},{r['delta_lsb']:.2f},{r['latency_us']},"
                    f"{r['class_flip']},{r['p4_holds']}\n")
    print("  ✓ CSV salvo com sucesso")
    
    # Imprime resumo
    print("\n" + "="*70)
    print("RELATÓRIO DE CARACTERIZAÇÃO — P4 (Invariância de Quantização)")
    print("="*70)
    print(f"Vetores testados: {stats['total_vectors']}")
    print(f"\nDivergência (Δ LSB):")
    print(f"  Média: {stats['delta_lsb_mean']:.2f} LSB")
    print(f"  Máximo: {stats['delta_lsb_max']:.2f} LSB")
    print(f"  Desvio padrão: {stats['delta_lsb_std']:.2f} LSB")
    print(f"\nLatência (ESP32):")
    print(f"  Média: {stats['latency_us_mean']:.0f} µs ({stats['latency_us_mean']/1000:.2f} ms)")
    print(f"  Mínimo: {stats['latency_us_min']} µs")
    print(f"  Máximo: {stats['latency_us_max']} µs")
    print(f"\nP4 (|p_f32 - p_int8| ≤ {DELTA_LIMITE} LSB):")
    print(f"  Violações: {stats['p4_violations']} ({stats['p4_violation_rate']*100:.1f}%)")
    if p4_violations:
        print(f"\n  Contraexemplos (primeiros 5):")
        for r in p4_violations[:5]:
            print(f"    {r['vector_type']}[{r['vector_index']}]: Δ={r['delta_lsb']:.2f} LSB, "
                  f"q_oracle={r['q_oracle']}, q_esp32={r['q_esp32']}")
    print(f"\nTrocas de classe: {stats['class_flips']} ({stats['class_flip_rate']*100:.1f}%)")
    print("="*70)
    
    return report

if __name__ == '__main__':
    base_dir = Path(__file__).resolve().parent
    weights_path = base_dir / 'pesos_float32.json'
    output_path = base_dir / 'caracterizacao_p4'
    
    print(f"Diretório de trabalho: {base_dir}")
    print(f"Procurando pesos em: {weights_path}")
    
    if not weights_path.exists():
        print(f"\nERRO CRÍTICO: Arquivo 'pesos_float32.json' não encontrado.")
        print("Certifique-se de que o script dump_pesos_h5.py foi executado com sucesso no WSL.")
        exit(1)
    
    print("\nCarregando pesos float32...")
    weights = load_weights(weights_path)
    for key, value in weights.items():
        print(f"  {key}: {value.shape}")
    
    print("\nIniciando caracterização com ESP32...")
    results = characterize_with_esp32(weights, n_vectors=50)
    
    if results:
        print("\nGerando relatório...")
        generate_report(results, output_path)
        print("\n✓ Caracterização concluída com sucesso!")
    else:
        print("\n✗ Caracterização falhou. Verifique a conexão serial.")