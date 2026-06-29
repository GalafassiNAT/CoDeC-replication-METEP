import torch
import os
import sys

_current_dir = os.path.dirname(os.path.abspath(__file__))
_codec_path = os.path.abspath(os.path.join(_current_dir, "..", "codec_baseline", "CoDeC"))
if _codec_path not in sys.path:
    sys.path.insert(0, _codec_path)

import class_models

def load_pretrained_baseline_model(base_dir: str = "codec_baseline/CoDeC") -> class_models.Mlp:
    weights_path = f"{base_dir}/models/adult_small_model_state_dict.dict"
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Arquivo de pesos não encontrado em {weights_path}")
        
    try:
        state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
        input_dim = state_dict['model.0.weight'].shape[1]
        
        if 'model.2.weight' in state_dict:
            hidden_dims = [state_dict['model.0.weight'].shape[0], state_dict['model.2.weight'].shape[0]]
        else:
            hidden_dims = [state_dict['model.0.weight'].shape[0]]
            
        model = class_models.Mlp(input_dim=input_dim, hidden_dims=hidden_dims)
        model.load_state_dict(state_dict)
        model.eval()
        
        print("✓ Modelo carregado com sucesso internamente!")
        return model 
        
    except Exception as e:
        raise RuntimeError(f"ERRO ao carregar o modelo: {e}") from e

