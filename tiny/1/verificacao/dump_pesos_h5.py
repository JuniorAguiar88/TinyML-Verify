# dump_pesos_h5.py - extrai pesos float32 do .h5 sem TensorFlow (versão corrigida)
import h5py
import json
import sys
import numpy as np

SRC = "/mnt/e/sistemas_de_verificacao/seminario/tiny/1/modelo_cardiaco_float32.h5"
DST = "/mnt/e/sistemas_de_verificacao/seminario/tiny/1/verificacao/pesos_float32.json"

def extract_weights_v2():
    """Extrai pesos de modelo Keras/TensorFlow com estrutura variável."""
    
    with h5py.File(SRC, "r") as f:
        # Primeiro, vamos inspecionar a estrutura
        print("Estrutura do arquivo:")
        def print_structure(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  Dataset: {name} - shape: {obj.shape}, dtype: {obj.dtype}")
            else:
                print(f"  Group: {name}")
        
        f.visititems(print_structure)
        print("\n" + "="*60 + "\n")
        
        # Agora extrair os pesos
        out = {}
        
        # Tentar diferentes estruturas possíveis
        # Estrutura 1: model_weights/dense_1/kernel:0
        # Estrutura 2: dense_1/kernel:0
        # Estrutura 3: layer_weights/dense_1/kernel:0
        
        def collect_dataset(name, obj):
            if isinstance(obj, h5py.Dataset):
                # Filtrar apenas arrays de pesos (kernel e bias)
                name_lower = name.lower()
                if any(keyword in name_lower for keyword in ['kernel', 'bias', 'dense']):
                    # Extrair o nome da camada
                    parts = name.split('/')
                    layer_name = None
                    param_name = None
                    
                    # Procurar por dense_1, dense_2, output
                    for part in parts:
                        if part.startswith('dense_') or part == 'output':
                            layer_name = part
                        elif part in ['kernel:0', 'bias:0', 'kernel', 'bias']:
                            param_name = part.replace(':0', '')
                    
                    if layer_name and param_name:
                        key = f"{layer_name}/{param_name}"
                        arr = obj[()]
                        out[key] = {
                            "shape": list(arr.shape),
                            "dtype": str(arr.dtype),
                            "data": arr.tolist() if arr.size < 10000 else "LARGE_ARRAY"
                        }
                        print(f"Extraído: {key} - shape: {arr.shape}")
        
        f.visititems(collect_dataset)
        
        if not out:
            print("\nERRO: Não foi possível encontrar pesos na estrutura esperada.")
            print("Tentando extração alternativa...")
            
            # Extração alternativa: procurar por qualquer array grande
            for key in f.keys():
                if isinstance(f[key], h5py.Group):
                    for subkey in f[key].keys():
                        obj = f[key][subkey]
                        if isinstance(obj, h5py.Dataset) and obj.size > 100:
                            out[f"{key}/{subkey}"] = {
                                "shape": list(obj.shape),
                                "dtype": str(obj.dtype),
                                "data": obj[()].tolist() if obj.size < 10000 else "LARGE_ARRAY"
                            }
                            print(f"Extraído (alternativo): {key}/{subkey}")
        
        return out

try:
    weights = extract_weights_v2()
    
    if weights:
        print(f"\n{'='*60}")
        print(f"Total de pesos extraídos: {len(weights)}")
        print(f"{'='*60}\n")
        
        # Salvar em JSON
        with open(DST, "w") as fh:
            json.dump(weights, fh, indent=2)
        
        print(f"OK -> {DST}")
        print(f"\nResumo:")
        for key, info in weights.items():
            print(f"  {key}: shape={info['shape']}, dtype={info['dtype']}")
    else:
        print("\nERRO: Nenhum peso foi extraído.")
        sys.exit(1)
        
except Exception as e:
    print(f"\nERRO durante extração: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)