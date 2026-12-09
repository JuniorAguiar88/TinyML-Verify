# test_inferencia.py - Testa inferencia INT8 no ESP32 via serial
import serial
import time
import random
import math

PORT = "COM8"
BAUD = 115200

def wait_ready(ser, timeout=10):
    """Aguarda mensagem READY do firmware"""
    t0 = time.time()
    buf = b""
    while time.time() - t0 < timeout:
        if ser.in_waiting:
            buf += ser.read(ser.in_waiting)
            if b"READY" in buf:
                print(buf.decode(errors='replace').strip())
                return True
        time.sleep(0.05)
    print("TIMEOUT aguardando READY")
    print(buf.decode(errors='replace'))
    return False

def send_vector(ser, x_int8):
    """Envia vetor INT8 e retorna (q, us)"""
    assert len(x_int8) == 187
    # Protocolo: 'V' + 187 bytes
    payload = b'V' + bytes(x & 0xFF for x in x_int8)
    ser.write(payload)
    
    # Le resposta: "q:X us:Y\n"
    line = ser.readline().decode(errors='replace').strip()
    if not line:
        return None, None
    
    # Parse
    parts = line.split()
    q = int(parts[0].split(':')[1])
    us = int(parts[1].split(':')[1])
    return q, us

def generate_test_vectors(seed=42):
    """Gera vetores de teste variados"""
    random.seed(seed)
    vectors = []
    
    # 1. Todos zeros
    vectors.append(("zeros", [0]*187))
    
    # 2. Todos maximos positivos
    vectors.append(("max_pos", [127]*187))
    
    # 3. Todos maximos negativos
    vectors.append(("max_neg", [-128]*187))
    
    # 4. Senoide quantizada
    vectors.append(("sine", [int(80 * math.sin(2 * math.pi * i / 187)) for i in range(187)]))
    
    # 5. Rampa crescente
    vectors.append(("ramp", [int(-128 + 255 * i / 186) for i in range(187)]))
    
    # 6-11. Aleatorios com sementes diferentes
    for s in range(6):
        random.seed(seed + s * 1000)
        vectors.append((f"rand_{s}", [random.randint(-128, 127) for _ in range(187)]))
    
    return vectors

def main():
    print(f"Abrindo {PORT} a {BAUD} baud...")
    ser = serial.Serial(PORT, BAUD, timeout=2)
    
    if not wait_ready(ser):
        ser.close()
        return
    
    print("\nGerando vetores de teste...")
    vectors = generate_test_vectors()
    
    print(f"\n{'Nome':<12} {'q':>5} {'us':>7} {'classe':>7}")
    print("-" * 38)
    
    latencies = []
    for name, x_int8 in vectors:
        q, us = send_vector(ser, x_int8)
        if q is None:
            print(f"{name:<12} ERRO")
            continue
        
        classe = 1 if q > 0 else 0
        print(f"{name:<12} {q:5d} {us:7d} {classe:7d}")
        latencies.append(us)
    
    ser.close()
    
    if latencies:
        latencies.sort()
        print(f"\n{'='*38}")
        print(f"Vetores testados: {len(latencies)}")
        print(f"Latencia (us): min={latencies[0]}, max={latencies[-1]}, mediana={latencies[len(latencies)//2]}")
        print(f"Latencia (ms): min={latencies[0]/1000:.2f}, max={latencies[-1]/1000:.2f}, mediana={latencies[len(latencies)//2]/1000:.2f}")

if __name__ == "__main__":
    main()