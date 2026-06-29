# CoDeC-XAI — Explicações Contrafactuais com Restrições de Integridade

> **Disciplina:** METEP — Metodologia e Técnicas de Pesquisa  
> **Autores:** Natanael A. T. Galafassi & Alyson G. Jorge  
> **Universidade:** 8º Período — Ciência da Computação

---

## 📋 Sobre o Projeto

Este repositório implementa experimentos de pesquisa sobre **Explicações Contrafactuais** (*Counterfactual Explanations*) em **IA Explicável** (*Explainable AI — XAI*), utilizando o framework [**CoDeC**](https://github.com/) (*Constraints-Guided Diverse Counterfactuals*) como base.

### Problema de Pesquisa

Modelos de aprendizado de máquina de alta capacidade (redes neurais, ensembles) funcionam como "caixas-pretas". Quando um modelo nega um empréstimo ou rejeita uma candidatura, o usuário precisa entender **o que precisaria mudar** na sua situação para obter um resultado diferente. Essa resposta é uma **explicação contrafactual**.

O desafio é que geradores puramente numéricos (como o [DiCE](https://github.com/interpretml/DiCE)) podem produzir explicações **logicamente inválidas** — por exemplo, sugerir "Doutorado com 5 anos de estudo". O framework **CoDeC** resolve isso com uma arquitetura de **Perturbar-e-Projetar**:

1. **Fase de Perturbação:** Um gerador numérico (ex.: DiCE) gera candidatos a contrafactuais otimizando proximidade e diversidade
2. **Fase de Projeção:** O solucionador lógico **Z3 SMT** corrige os candidatos que violam regras de negócio (*Denial Constraints — DCs*)

### Objetivo Atual

1. **Reproduzir o baseline do CoDeC** utilizando o DiCE como gerador em diferentes datasets (`adult_small`, `adult`, `nyhouse`)
2. **Avaliar a taxa de violação (TV)** dos contrafactuais gerados antes e depois da projeção Z3
3. **Experimentar diferentes algoritmos geradores** de CFs (DiCE Random, DiCE Genetic, Wachter, CEM) acoplados ao CoDeC
4. **Comparar métricas** de proximidade, diversidade e viabilidade entre os algoritmos

---

## 🏗️ Estrutura do Repositório

```
codigo/
├── Library Test.ipynb            # Notebook principal de experimentação
├── extra-requirements.txt        # Dependências unificadas (pip)
├── src/                          # Módulos Python do projeto
│   ├── __init__.py
│   ├── data_loader.py            # Carregador de datasets do baseline
│   ├── models.py                 # Carregador do modelo MLP pré-treinado
│   └── constraints.py            # Verificador de DCs + cálculo da Taxa de Violação (TV)
├── codec_baseline/CoDeC/         # Repositório original do CoDeC (baseline)
│   ├── gui.py                    # Interface gráfica completa do CoDeC
│   ├── class_models.py           # Arquitetura MLP do baseline
│   ├── data/                     # Datasets CSV (adult, adult_small, nyhouse)
│   ├── constraints/              # Denial Constraints em formato texto
│   └── models/                   # Pesos pré-treinados (.dict)
├── data/                         # (Futuro) Dados adicionais do experimento
├── notebooks/                    # (Futuro) Notebooks de análise complementares
└── results/                      # (Futuro) Resultados e métricas exportadas
```

---

## ⚙️ Pré-Requisitos e Instalação

### 1. Instalar o Conda ou Micromamba

Você precisa de um gerenciador de ambientes Python. Recomendamos o **Micromamba** (mais rápido) ou **Miniconda**.

#### Opção A: Micromamba (recomendado)

```bash
# Linux / macOS
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)

# Após a instalação, reinicie o terminal e verifique:
micromamba --version
```

#### Opção B: Miniconda

```bash
# Linux
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh

# Inicializar o shell
~/miniconda3/bin/conda init bash

# Reinicie o terminal e verifique:
conda --version
```

> **Windows:** Baixe o instalador em [miniconda.io](https://docs.anaconda.com/miniconda/) e siga o instalador gráfico.

---

### 2. Criar o Ambiente Virtual

O projeto utiliza **Python 3.11** (versão testada e estável para todas as dependências).

#### Com Micromamba:

```bash
micromamba create -n CoDeC python=3.11 -y
micromamba activate CoDeC
```

#### Com Conda:

```bash
conda create -n CoDeC python=3.11 -y
conda activate CoDeC
```

---

### 3. Instalar as Dependências

Dentro do ambiente ativado, na raiz do repositório (`codigo/`):

```bash
pip install -r extra-requirements.txt
```

Este arquivo unifica **todas** as dependências necessárias — tanto para os nossos módulos (`src/`) quanto para o baseline do CoDeC (`gui.py`).

---

### 4. Registrar o Kernel do Jupyter

Para que o VS Code (ou Jupyter) reconheça o ambiente:

```bash
python -m ipykernel install --user --name CoDeC --display-name "Python (CoDeC)"
```

Depois, no VS Code, selecione o kernel **"Python (CoDeC)"** no canto superior direito do notebook.

---

## 🚀 Como Rodar

### Notebooks de Experimentação

1. Abra o VS Code na pasta `codigo/`
2. Abra o arquivo `Library Test.ipynb`
3. Selecione o kernel **"Python (CoDeC)"**
4. Execute as células sequencialmente:
   - **Célula 1-2:** Importações e verificação do ambiente
   - **Célula 3:** Carregamento do dataset `adult_small`
   - **Célula 4:** Carregamento das Denial Constraints via `BaselineDatasetLoader`
   - **Célula 5:** Carregamento do modelo MLP pré-treinado
   - **Célula 6:** Geração de contrafactuais via DiCE
   - **Célula 7+:** Cálculo da Taxa de Violação (TV)

### Interface Gráfica do CoDeC (gui.py)

Para executar a interface gráfica completa do CoDeC original:

```bash
cd codec_baseline/CoDeC
python gui.py
```

---

## ⚠️ Ajuste Obrigatório: Parâmetro de Janela (Windows vs Linux)

O arquivo `codec_baseline/CoDeC/gui.py` contém um parâmetro de maximização da janela na **linha ~1690** que difere entre sistemas operacionais.

**Estado atual no repositório (configurado para Linux):**

```python
# self.root.state('zoomed')          # Windows - maximize
self.root.attributes('-zoomed', True) # Linux
```

### Se você estiver no Windows:

Abra o arquivo `codec_baseline/CoDeC/gui.py`, localize a linha ~1690 e inverta os comentários:

```python
self.root.state('zoomed')              # Windows - maximize
# self.root.attributes('-zoomed', True) # Linux
```

### Se você estiver no macOS:

```python
# self.root.state('zoomed')            # Windows
# self.root.attributes('-zoomed', True) # Linux
self.root.attributes('-fullscreen', False)
self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}")
```

> **Sem este ajuste**, a GUI pode travar ou não maximizar corretamente ao abrir.

---

## 📊 Métricas de Avaliação

### Taxa de Violação (TV)

A principal métrica implementada no módulo `src/constraints.py`:

```
TV = Número de CFs inválidos / Total de CFs
```

Um CF é considerado **inválido** se viola **pelo menos uma** Denial Constraint.

#### Exemplo de uso no notebook:

```python
from src.constraints import calcular_taxa_violacao

resultado = calcular_taxa_violacao(
    cf_df=cf_sem_label,         # DataFrame de contrafactuais
    factual=factual_series,     # Instância original (query)
    raw_dcs=data_bundle["raw_dcs"]  # Lista de DCs do dataset
)

print(f"Taxa de Violação: {resultado['taxa_violacao']:.2%}")
```

### Denial Constraints do `adult_small`

| DC | Regra | Significado |
|----|-------|-------------|
| DC₁ | `¬{ t0.Education == t1.Education ∧ t0.Edu_Num != t1.Edu_Num }` | Se Education for igual, Edu_Num deve ser igual |
| DC₂ | `¬{ t0.Occupation == "Exec_managerial" ∧ t0.Hours <= 35 }` | Exec_managerial não pode ter ≤35 horas |

---

## 📚 Referências Principais

- **CoDeC:** Deutch, D. et al. (2026). *Constraints-Guided Diverse Counterfactuals.* EDBT.
- **DiCE:** Mothilal, R. K. et al. (2020). *Explaining ML Classifiers through Diverse Counterfactual Explanations.* FAT*.
- **Wachter:** Wachter, S. et al. (2018). *Counterfactual Explanations Without Opening the Black Box.* Harvard Journal of Law & Technology.
- **FACE:** Poyiadzi, R. et al. (2020). *FACE: Feasible and Actionable Counterfactual Explanations.* AIES.
- **MACE:** Karimi, A. H. et al. (2020). *Model-Agnostic Counterfactual Explanations for Consequential Decisions.* AISTATS.

---

## 🤝 Contribuindo

1. Clone o repositório
2. Crie o ambiente conforme as instruções acima
3. Crie uma branch para suas alterações: `git checkout -b minha-feature`
4. Após finalizar, abra um Pull Request
