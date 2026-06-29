import re
import z3
import pandas as pd
import numpy as np


# ────────────────────────────────────────────────────────────────────
#  Parsing de Denial Constraints (DCs) a partir do formato texto
# ────────────────────────────────────────────────────────────────────

def _parse_dc_predicados(dc_text: str) -> list[tuple[str, str, str]]:
    """
    Extrai os predicados de uma DC no formato:
        ¬{ t0.Col1 == t1.Col1 ∧ t0.Col2 != t1.Col2 }
    Retorna uma lista de tuplas (lhs, operador, rhs).
    """
    pattern = r'([\w.]+)\s*([<>=!]=?)\s*([\w."]+)'
    matches = re.findall(pattern, dc_text)
    predicados = []
    for lhs, op, rhs in matches:
        # Remove aspas de valores literais como "Exec_managerial"
        rhs_clean = rhs.strip('"')
        predicados.append((lhs, op, rhs_clean))
    return predicados


def _avaliar_predicado(pred: tuple[str, str, str],
                       factual: pd.Series,
                       cf: pd.Series) -> bool:
    """
    Avalia um predicado individual retornando True se a condição
    INTERNA à DC for satisfeita (o que significa violação, pois a DC
    é uma negação ¬{...}).

    Convenção do CoDeC:
      - t0 = tupla de referência (factual original)
      - t1 = tupla candidata (contrafactual gerado)
      - Se o rhs for um literal (sem 't0.' ou 't1.'), é uma constante.
    """
    lhs_str, op, rhs_str = pred

    # --- Resolver lado esquerdo ---
    if lhs_str.startswith('t0.'):
        col = lhs_str.replace('t0.', '')
        lhs_val = factual[col]
    elif lhs_str.startswith('t1.'):
        col = lhs_str.replace('t1.', '')
        lhs_val = cf[col]
    else:
        lhs_val = lhs_str

    # --- Resolver lado direito ---
    if rhs_str.startswith('t0.'):
        col = rhs_str.replace('t0.', '')
        rhs_val = factual[col]
    elif rhs_str.startswith('t1.'):
        col = rhs_str.replace('t1.', '')
        rhs_val = cf[col]
    else:
        # Tentar converter para número; caso contrário, manter string
        try:
            rhs_val = float(rhs_str)
            if rhs_val == int(rhs_val):
                rhs_val = int(rhs_val)
        except ValueError:
            rhs_val = rhs_str

    # --- Avaliar operador ---
    if op == '==':
        return lhs_val == rhs_val
    elif op == '!=':
        return lhs_val != rhs_val
    elif op == '<=':
        return float(lhs_val) <= float(rhs_val)
    elif op == '>=':
        return float(lhs_val) >= float(rhs_val)
    elif op == '<':
        return float(lhs_val) < float(rhs_val)
    elif op == '>':
        return float(lhs_val) > float(rhs_val)
    else:
        raise ValueError(f"Operador desconhecido: {op}")


def _dc_violada(dc_text: str, factual: pd.Series, cf: pd.Series) -> bool:
    """
    Verifica se uma DC individual é VIOLADA por um contrafactual.

    Uma DC tem a forma ¬{ P1 ∧ P2 ∧ ... }. A DC é violada quando
    TODOS os predicados internos são satisfeitos simultaneamente
    (pois a negação do conjunto inteiro é falsa).

    Retorna True se a DC for violada (CF inválido para esta regra).
    """
    predicados = _parse_dc_predicados(dc_text)
    if not predicados:
        return False
    return all(_avaliar_predicado(p, factual, cf) for p in predicados)


# ────────────────────────────────────────────────────────────────────
#  Função principal: Taxa de Violação (TV)
# ────────────────────────────────────────────────────────────────────

def calcular_taxa_violacao(
    cf_df: pd.DataFrame,
    factual: pd.Series,
    raw_dcs: list[str],
    verbose: bool = True
) -> dict:
    """
    Calcula a Taxa de Violação (TV) de um conjunto de contrafactuais.

        TV = Nº de CFs inválidos / Total de CFs

    Um CF é considerado inválido se violar **pelo menos uma** DC.

    Parâmetros
    ----------
    cf_df : pd.DataFrame
        DataFrame com os contrafactuais gerados (formato original,
        com colunas como 'Education', 'Edu_Num', 'Occupation', 'Hours').
    factual : pd.Series
        A instância factual (query) original que gerou os CFs.
    raw_dcs : list[str]
        Lista de DCs no formato texto bruto, ex.:
        ['¬{ t0.Education == t1.Education ∧ t0.Edu_Num != t1.Edu_Num }', ...]
    verbose : bool
        Se True, imprime relatório detalhado.

    Retorna
    -------
    dict com:
        - 'taxa_violacao' (float): TV entre 0.0 e 1.0
        - 'total_cfs' (int): quantidade total de CFs avaliados
        - 'cfs_invalidos' (int): quantidade de CFs que violaram ≥1 DC
        - 'detalhes' (pd.DataFrame): tabela com a avaliação de cada CF
          contra cada DC (True = violou)
    """
    total_cfs = len(cf_df)
    if total_cfs == 0:
        return {
            'taxa_violacao': 0.0,
            'total_cfs': 0,
            'cfs_invalidos': 0,
            'detalhes': pd.DataFrame(),
        }

    # Matriz de violação: linhas = CFs, colunas = DCs
    resultados = []
    for idx, cf_row in cf_df.iterrows():
        linha = {}
        for dc_idx, dc_text in enumerate(raw_dcs):
            linha[f'DC_{dc_idx + 1}'] = _dc_violada(dc_text, factual, cf_row)
        resultados.append(linha)

    detalhes = pd.DataFrame(resultados, index=cf_df.index)
    detalhes['violou_alguma'] = detalhes.any(axis=1)

    cfs_invalidos = int(detalhes['violou_alguma'].sum())
    taxa_violacao = cfs_invalidos / total_cfs

    if verbose:
        print("=" * 60)
        print("  📊 Relatório de Taxa de Violação (TV)")
        print("=" * 60)
        print(f"\n  DCs avaliadas ({len(raw_dcs)}):")
        for i, dc in enumerate(raw_dcs):
            violacoes_dc = int(detalhes[f'DC_{i + 1}'].sum())
            print(f"    DC_{i + 1}: {dc}")
            print(f"           → {violacoes_dc}/{total_cfs} CFs violaram esta DC\n")
        print(f"  Total de CFs avaliados : {total_cfs}")
        print(f"  CFs inválidos (≥1 DC)  : {cfs_invalidos}")
        print(f"  ─────────────────────────────────────")
        print(f"  ✅ Taxa de Violação (TV) = {cfs_invalidos}/{total_cfs}"
              f" = {taxa_violacao:.4f} ({taxa_violacao * 100:.2f}%)")
        print("=" * 60)

    return {
        'taxa_violacao': taxa_violacao,
        'total_cfs': total_cfs,
        'cfs_invalidos': cfs_invalidos,
        'detalhes': detalhes,
    }


# ────────────────────────────────────────────────────────────────────
#  Classe original preservada (ConstraintManager)
# ────────────────────────────────────────────────────────────────────

class ConstraintManager:
    """
    Gerencia as Denial Constraints (DCs) tanto para verificação em Python
    quanto para a projeção no SMT Solver (Z3).
    """
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name

    def check_python_dc(self, factual, counterfactual):
        """
        Função de Verificação (Python puro).
        Retorna True se o CF for INVÁLIDO (viola a regra).
        Exemplo para Adult: Ninguém pode ter mais escolaridade do que a original.
        """
        violated = False
        # Exemplo: Education_Num (Edu_Num) não pode aumentar
        if counterfactual['Edu_Num'] > factual['Edu_Num']:
            violated = True
        
        # Você adicionará aqui as outras regras de negócio conforme o dataset
        return violated

    def get_z3_projection_constraints(self, solver, original_instance, feature_names):
        """
        Fórmula Z3 (Motor de projeção do CoDeC).
        Adiciona as restrições ao solver para garantir que a saída seja válida.
        """
        # Criação das variáveis simbólicas baseadas nas features
        vars = {name: z3.Real(name) for name in feature_names}
        
        # Exemplo de restrição: Edu_Num do contrafactual não pode superar o original
        # original_instance['Edu_Num'] é o valor factual
        orig_edu = original_instance['Edu_Num']
        solver.add(vars['Edu_Num'] <= orig_edu)
        
        return vars