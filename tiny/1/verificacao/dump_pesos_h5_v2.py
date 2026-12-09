#!/usr/bin/env python3
"""Extrai pesos do modelo float32 .h5 para JSON, com exploração de estrutura."""
import h5py
import json
import sys
import numpy as np

def explore_structure(group, prefix=""):
    """Explora recursivamente a estrutura do arquivo HDF5."""
    for key in group.keys():
        item = group[key]
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Group):
            print(f"GROUP: {path}")
            explore_structure(item, path)
        elif isinstance(item, h5py.Dataset):
            print(f"DATASET: {path} - shape: {item.shape}, dtype: {item.dtype}")

def extract_weights(filepath):
    """Extrai pesos do modelo Keras."""
    weights = {}
    
    with h5py.File(filepath, 'r') as f:
        print("\n=== EXPLORANDO ESTRUTURA ===")
        explore_structure(f)
        print("\n=== EXTRAINDO PESOS ===\n")
        
        # Tentativa 1: Estrutura moderna (model_weights)
        if 'model_weights' in f:
            root = f['model_weights']
        else:
            root = f
        
        # Procurar camadas dense
        for layer_name in ['dense_1', 'dense_2', 'output', 'dense', 'dense_3']:
            if layer_name not in root:
                continue
                
            layer_group = root[layer_name]
            print(f"Encontrada camada: {layer_name}")
            
            # Procurar kernel e bias
            kernel = None
            bias = None
            
            # Percorrer todos os datasets na camada
            for key in layer_group.keys():
                item = layer_group[key]
                
                # Pode estar aninhado
                if isinstance(item, h5py.Group):
                    for subkey in item.keys():
                        subitem = item[subkey]
                        if isinstance(subitem, h5py.Dataset):
                            if 'kernel' in subkey.lower():
                                kernel = subitem[()]
                                print(f"  Kernel encontrado em {key}/{subkey}")
                            elif 'bias' in subkey.lower():
                                bias = subitem[()]
                                print(f"  Bias encontrado em {key}/{subkey}")
                
                elif isinstance(item, h5py.Dataset):
                    if 'kernel' in key.lower():
                        kernel = item[()]
                        print(f"  Kernel encontrado em {key}")
                    elif 'bias' in key.lower():
                        bias = item[()]
                        print(f"  Bias encontrado em {key}")
            
            if kernel is not None:
                weights[f"{layer_name}/kernel"] = {
                    'shape': list(kernel.shape),
                    'dtype': str(kernel.dtype),
                    'data': kernel.tolist()
                }
                print(f"  ✓ Kernel extraído: shape {kernel.shape}")
            
            if bias is not None:
                weights[f"{layer_name}/bias"] = {
                    'shape': list(bias.shape),
                    'dtype': str(bias.dtype),
                    'data': bias.tolist()
                }
                print(f"  ✓ Bias extraído: shape {bias.shape}")
    
    return weights

if __name__ == "__main__":
    # Caminho para o modelo
    model_path = "/mnt/e/sistemas_de_verificacao/seminario/tiny/1/modelo_cardiaco_float32.h5"
    output_path = "/mnt/e/sistemas_de_verificacao/seminario/tiny/1/verificacao/pesos_float32.json"
    
    print(f"Lendo modelo de: {model_path}")
    
    weights = extract_weights(model_path)
    
    if not weights:
        print("\n❌ ERRO: Nenhum peso foi extraído!")
        sys.exit(1)
    
    print(f"\n✅ Total de tensores extraídos: {len(weights)}")
    
    # Salvar JSON
    with open(output_path, 'w') as f:
        json.dump(weights, f, indent=2)
    
    print(f"✅ Pesos salvos em: {output_path}")
    
    # Resumo
    print("\n=== RESUMO ===")
    for name, info in weights.items():
        print(f"{name}: {info['shape']} ({info['dtype']})")