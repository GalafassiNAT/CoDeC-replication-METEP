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

    def load_titanic(self):
        """
        Carrega e pré-processa o dataset Titanic via seaborn.
        Retorna DataFrames brutos (sem encoding) prontos para sklearn Pipeline + DiCE.
        Title é derivado de Sex + Age; Cabin_Class é proxy via Fare (ver titanic_DCs.txt).
        """
        import seaborn as sns

        df_raw = sns.load_dataset('titanic')
        df = df_raw[['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']].copy()
        df.columns = ['label', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

        def _make_title(row):
            if pd.isna(row['Age']) or row['Age'] <= 12:
                return 'Child'
            return 'Mr' if row['Sex'] == 'male' else 'Mrs'

        df['Title'] = df.apply(_make_title, axis=1)
        df['Age']      = df['Age'].fillna(df['Age'].median())
        df['Fare']     = df['Fare'].fillna(df['Fare'].median())
        df['Embarked'] = df['Embarked'].fillna('S')
        for col in ['Sex', 'Embarked', 'Title']:
            df[col] = df[col].astype('object')
        df['Pclass'] = df['Pclass'].astype(int)
        df = df.dropna().reset_index(drop=True)

        path_constraints = f"{self.base_dir}/constraints/titanic_DCs.txt"
        with open(path_constraints, 'r') as f:
            raw_dcs = [ln for ln in f.read().splitlines() if ln.strip()]

        y = df['label']
        train_df, test_df, _, _ = train_test_split(
            df, y, test_size=0.2, random_state=0, stratify=y)

        print(f"✓ Dataset [Titanic] carregado: {len(df)} linhas.")
        print(f"✓ {len(raw_dcs)} Denial Constraints mapeadas.")

        return {
            "train_df": train_df.reset_index(drop=True),
            "test_df":  test_df.reset_index(drop=True),
            "cont_features": ['Age', 'Fare', 'SibSp', 'Parch'],
            "cat_features":  ['Pclass', 'Sex', 'Embarked', 'Title'],
            "outcome_name": "label",
            "raw_dcs": raw_dcs,
        }

    def load_credit_card(self):
        """
        Carrega o dataset Default Credit Card (UCI ID=350) via ucimlrepo.
        Seleciona 8 features-chave; todas tratadas como contínuas para evitar
        TypeError do DiCE com inteiros categoricais no pandas 2.x.
        """
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=350)
        col_map = {
            'X1':  'LIMIT_BAL', 'X2':  'SEX',       'X3':  'EDUCATION',
            'X4':  'MARRIAGE',  'X5':  'AGE',        'X6':  'PAY_0',
            'X12': 'BILL_AMT1', 'X18': 'PAY_AMT1',
        }
        keep_cols = list(col_map.values())
        df = ds.data.features.rename(columns=col_map)[keep_cols].copy()
        df['label'] = ds.data.targets.values.ravel()
        for col in keep_cols + ['label']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna().astype(int).reset_index(drop=True)

        path_constraints = f"{self.base_dir}/constraints/credit_DCs.txt"
        with open(path_constraints, 'r') as f:
            raw_dcs = [ln for ln in f.read().splitlines() if ln.strip()]

        y = df['label']
        train_df, test_df, _, _ = train_test_split(
            df, y, test_size=0.2, random_state=0, stratify=y)

        print(f"✓ Dataset [Default Credit Card] carregado: {len(df)} linhas.")
        print(f"✓ {len(raw_dcs)} Denial Constraints mapeadas.")

        return {
            "train_df": train_df.reset_index(drop=True),
            "test_df":  test_df.reset_index(drop=True),
            "cont_features": keep_cols,
            "cat_features":  [],
            "outcome_name": "label",
            "raw_dcs": raw_dcs,
        }