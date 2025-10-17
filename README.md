# Análise Não Supervisionada de Sequências de Proteínas (SCOP)

Projeto de análise de dados não supervisionada utilizando clustering em sequências de proteínas da base SCOP ASTRAL 2.08.

## Etapas realizadas
- Extração das sequências de proteínas (.fa)
- Geração de atributos com K-mer (2x2 com skip)
- Criação da matriz binária de presença/ausência
- Redução de dimensionalidade com PCA (300 componentes)
- Teste de algoritmos de cluster (KMeans, Hierarchical, DBSCAN, Spectral)
- Cálculo das métricas internas (Silhouette, Davies-Bouldin, Calinski-Harabasz)
- Correlação com métrica externa (F1-Score)
- Seleção do melhor modelo com base nas métricas

## Ferramentas
- Python 3.11
- scikit-learn
- matplotlib
- seaborn
- numpy / pandas

## Como executar
```bash
pip install -r requirements.txt
python main.py
