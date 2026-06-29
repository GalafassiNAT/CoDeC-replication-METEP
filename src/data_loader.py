import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

class BaselineDatasetLoader:
    """
    Componente para carregar e isolar os dados do baseline do CoDeC,
    sincronizado com as colunas reais identificadas no subconjunto compactado.
    """
    def __init__(self, base_dir="codec_baseline/CoDeC"):
        self.base_dir = base_dir
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    def load_adult_baseline(self, use_small=True):
        """
        Carrega o dataset Adult Income reduzido mapeando as colunas reais do arquivo.
        """
        file_name = "adult_small.csv" if use_small else "adult.csv"
        path_data = f"{self.base_dir}/data/{file_name}"
        path_constraints = f"{self.base_dir}/constraints/adult_small_DCs.txt" if use_small else f"{self.base_dir}/constraints/adult_DCs.txt"
        
        # Carregamento seguro do arquivo dos autores
        df = pd.read_csv(path_data)
        
        if use_small:
            # Colunas reais encontradas via inspeção do head
            categorical_features = ['Education', 'Occupation']
            continuous_features = ['Edu_Num', 'Hours']
            target_column = 'label'
        else:
            categorical_features = ['workclass', 'education', 'marital_status', 'occupation', 'relationship', 'race', 'sex', 'native_country']
            continuous_features = ['age', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
            target_column = 'income'

        encoded_cat  = self.encoder.fit_transform(df[categorical_features])
        cat_feature_names = self.encoder.get_feature_names_out(categorical_features)

        df_encoded = pd.DataFrame(encoded_cat, columns=cat_feature_names)
        df_con = df[continuous_features].reset_index(drop=True)
        X = pd.concat([df_encoded, df_con], axis=1)
        y = df[target_column]
        
        # Split estável de Treino/Teste (Reprodutibilidade estrita exigida em METEP via seed 42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Leitura das Denial Constraints em formato texto brutas do paper
        with open(path_constraints, 'r') as f:
            raw_constraints = f.read().splitlines()
            
        print(f"✓ Dataset [{file_name}] carregado com sucesso.")
        print(f"✓ {len(raw_constraints)} Restrições de Negação (DCs) mapeadas para o pipeline.")
        
        return {
            "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test,
            "raw_dcs": raw_constraints
        }