# meu_trabalho_completo_corrigido.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.metrics import silhouette_score, f1_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
import re
import warnings
warnings.filterwarnings('ignore')

print("=== ANÁLISE COMPLETA DE PROTEÍNAS - VERSÃO FINAL CORRIGIDA ===")

# 1. Ler e organizar sequências
print("1. LENDO E ORGANIZANDO SEQUÊNCIAS...")
sequencias = []
cabecalhos = []
classes = []

with open('Arquivo1.txt', 'r') as arquivo:
    sequencia_atual = ""
    cabecalho_atual = ""
    
    for linha in arquivo:
        linha = linha.strip()
        if linha.startswith('>'):
            if cabecalho_atual and sequencia_atual:
                cabecalhos.append(cabecalho_atual)
                sequencias.append(sequencia_atual)
                match = re.search(r'a\.\d+\.\d+\.\d+', cabecalho_atual)
                classes.append(match.group() if match else 'desconhecida')
            cabecalho_atual = linha
            sequencia_atual = ""
        elif linha:
            sequencia_atual += linha
    
    if cabecalho_atual and sequencia_atual:
        cabecalhos.append(cabecalho_atual)
        sequencias.append(sequencia_atual)
        match = re.search(r'a\.\d+\.\d+\.\d+', cabecalho_atual)
        classes.append(match.group() if match else 'desconhecida')

print(f"   ✅ {len(sequencias)} sequências carregadas")

# 2. Análise básica
print("\n2. ANÁLISE BÁSICA...")
tamanhos = [len(seq) for seq in sequencias]
print(f"   - Tamanho mínimo: {min(tamanhos)}")
print(f"   - Tamanho máximo: {max(tamanhos)}")
print(f"   - Tamanho médio: {sum(tamanhos)/len(tamanhos):.1f}")

contador_classes = Counter(classes)
print(f"   - Classes encontradas: {len(contador_classes)}")
print("\n   📊 Distribuição das classes:")
for classe, quant in contador_classes.most_common(10):
    print(f"     {classe}: {quant} sequências")

# 3. CONVERTER sequências para MAIÚSCULAS
print("\n3. CONVERTENDO SEQUÊNCIAS PARA MAIÚSCULAS...")
sequencias_upper = [seq.upper() for seq in sequencias]

# 4. CORREÇÃO: Criar características Kmer 2X2 CORRETO
print("\n4. CRIANDO CARACTERÍSTICAS KMER 2X2 CORRETO...")
aminoacidos = 'ACDEFGHIKLMNPQRSTVWY'

# Gerar TODOS os pares 2X2 possíveis (AA_X_BB)
print("   🔄 Gerando todas as combinações 2X2 possíveis...")
todos_os_pares_2x2 = []
for aa1 in aminoacidos:
    for aa2 in aminoacidos:
        for aa3 in aminoacidos:
            for aa4 in aminoacidos:
                par_2x2 = f"{aa1}{aa2}_X_{aa3}{aa4}"
                todos_os_pares_2x2.append(par_2x2)

par_para_indice = {par: idx for idx, par in enumerate(todos_os_pares_2x2)}
print(f"   ✅ {len(todos_os_pares_2x2)} pares 2X2 possíveis criados")

def extrair_pares_2x2_correto(sequencia, skip=2):
    """Extrai pares no formato 2X2: AAXBB, ABXCD, etc."""
    pares = []
    for i in range(len(sequencia) - (2 + skip + 1)):
        if i + 2 + skip + 1 <= len(sequencia):
            parte1 = sequencia[i:i+2]    # Primeiros 2 aminoácidos
            parte2 = sequencia[i+skip:i+skip+2]  # Últimos 2 aminoácidos (após skip)
            if len(parte1) == 2 and len(parte2) == 2:
                par_2x2 = f"{parte1}_X_{parte2}"
                pares.append(par_2x2)
    return pares

# Testar com sequência conhecida
print("   🧪 Testando extração 2X2...")
seq_teste = "ACDEFGHIK"
pares_teste = extrair_pares_2x2_correto(seq_teste, skip=2)
print(f"     Sequência: {seq_teste}")
print(f"     Pares 2X2 extraídos: {pares_teste[:8]}...")

# 5. CORREÇÃO: Criar matriz binária com pares 2X2
print("\n5. CRIANDO MATRIZ BINÁRIA 2X2...")
num_sequencias = min(400, len(sequencias_upper))  # Usar mais sequências
matriz_binaria = np.zeros((num_sequencias, len(todos_os_pares_2x2)), dtype=int)

print(f"   🔬 Processando {num_sequencias} sequências...")
sequencias_com_pares = 0

for i in range(num_sequencias):
    if i % 50 == 0:
        print(f"      Processando sequência {i+1}/{num_sequencias}")
    
    pares = extrair_pares_2x2_correto(sequencias_upper[i], skip=2)
    if pares:
        sequencias_com_pares += 1
        pares_unicos = set(pares)
        
        for par in pares_unicos:
            if par in par_para_indice:
                matriz_binaria[i, par_para_indice[par]] = 1

print(f"   ✅ Matriz binária criada: {matriz_binaria.shape}")
print(f"   📊 Sequências com pares válidos: {sequencias_com_pares}/{num_sequencias}")

# 6. Verificar matriz
total_uns = np.sum(matriz_binaria)
densidade = total_uns / (matriz_binaria.shape[0] * matriz_binaria.shape[1])
print(f"   📊 Total de '1's na matriz: {total_uns}")
print(f"   📊 Densidade da matriz: {densidade:.6f}")
print(f"   📊 Média de pares por sequência: {total_uns/num_sequencias:.1f}")

if total_uns == 0:
    print("   ❌ PROBLEMA: Matriz vazia! Verificando extração...")
    # Debug: verificar uma sequência específica
    seq_debug = sequencias_upper[0]
    print(f"   Sequência debug: {seq_debug[:50]}...")
    pares_debug = extrair_pares_2x2_correto(seq_debug, skip=2)
    print(f"   Pares extraídos: {pares_debug[:10]}")
    exit()

# 7. Aplicar PCA
print("\n6. APLICANDO PCA...")

# Remover colunas com variância zero
variancias = np.var(matriz_binaria, axis=0)
colunas_validas = variancias > 0
matriz_filtrada = matriz_binaria[:, colunas_validas]

print(f"   ✅ Matriz filtrada: {matriz_filtrada.shape}")
print(f"   📊 Colunas removidas: {np.sum(~colunas_validas)}")

if matriz_filtrada.shape[1] == 0:
    print("   ❌ PROBLEMA: Matriz filtrada vazia!")
    exit()

scaler = StandardScaler()
dados_normalizados = scaler.fit_transform(matriz_filtrada)

n_componentes = min(100, matriz_filtrada.shape[1], num_sequencias-1)
pca = PCA(n_components=n_componentes)
dados_pca = pca.fit_transform(dados_normalizados)

print(f"   ✅ PCA aplicado: {dados_pca.shape}")
print(f"   📊 Variância explicada total: {pca.explained_variance_ratio_.sum():.4f}")
print(f"   📊 Variância dos primeiros 10 componentes: {pca.explained_variance_ratio_[:10].sum():.4f}")

# 8. Função de avaliação completa
def avaliar_clustering(dados, rotulos, classes_reais):
    """Calcula múltiplas métricas de avaliação"""
    if len(set(rotulos)) <= 1:
        return None
    
    n_clusters = len(set(rotulos))
    if n_clusters >= len(dados):
        return None
    
    try:
        metrics = {
            'Silhouette': silhouette_score(dados, rotulos),
            'Davies_Bouldin': davies_bouldin_score(dados, rotulos),
            'Calinski_Harabasz': calinski_harabasz_score(dados, rotulos),
            'F1_Score': f1_score(classes_reais, rotulos, average='weighted'),
            'N_Clusters_Eff': n_clusters
        }
        return metrics
    except:
        return None

# 9. Clustering com múltiplos algoritmos
print("\n7. TESTANDO ALGORITMOS DE CLUSTERING...")

# Converter classes para números
classes_usadas = classes[:num_sequencias]
classes_unicas = list(set(classes_usadas))
classe_para_numero = {classe: idx for idx, classe in enumerate(classes_unicas)}
classes_numericas = [classe_para_numero[classe] for classe in classes_usadas]

print(f"   🔬 Usando {len(classes_unicas)} classes para validação")

resultados = []

# K-Means
print("   🔄 Testando K-Means...")
for k in range(2, min(15, len(set(classes_numericas)) + 3)):
    try:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        rotulos_kmeans = kmeans.fit_predict(dados_pca)
        
        metrics = avaliar_clustering(dados_pca, rotulos_kmeans, classes_numericas)
        if metrics:
            resultados.append({
                'Algoritmo': f'KMeans',
                'Config': f'k={k}',
                **metrics
            })
    except:
        continue

# Hierarchical Clustering
print("   🔄 Testando Hierarchical Clustering...")
for k in range(2, min(15, len(set(classes_numericas)) + 3)):
    for linkage in ['ward', 'complete', 'average']:
        try:
            hierarchical = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            rotulos_hierarchical = hierarchical.fit_predict(dados_pca)
            
            metrics = avaliar_clustering(dados_pca, rotulos_hierarchical, classes_numericas)
            if metrics:
                resultados.append({
                    'Algoritmo': f'Hierarchical',
                    'Config': f'k={k}, linkage={linkage}',
                    **metrics
                })
        except:
            continue

# DBSCAN
print("   🔄 Testando DBSCAN...")
# Primeiro encontrar um epsilon razoável
neighbors = NearestNeighbors(n_neighbors=5)
neighbors_fit = neighbors.fit(dados_pca)
distances, indices = neighbors_fit.kneighbors(dados_pca)
distances = np.sort(distances[:, -1], axis=0)

# Testar diferentes valores de epsilon
for eps in [0.1, 0.2, 0.3, 0.4, 0.5]:
    for min_samples in [2, 3, 5]:
        try:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            rotulos_dbscan = dbscan.fit_predict(dados_pca)
            
            if len(set(rotulos_dbscan)) > 1 and len(set(rotulos_dbscan)) < len(dados_pca) // 2:
                metrics = avaliar_clustering(dados_pca, rotulos_dbscan, classes_numericas)
                if metrics:
                    resultados.append({
                        'Algoritmo': f'DBSCAN',
                        'Config': f'eps={eps}, min_samples={min_samples}',
                        **metrics
                    })
        except:
            continue

# Spectral Clustering
print("   🔄 Testando Spectral Clustering...")
for k in range(2, min(10, len(set(classes_numericas)) + 2)):
    try:
        spectral = SpectralClustering(n_clusters=k, random_state=42, affinity='rbf')
        rotulos_spectral = spectral.fit_predict(dados_pca)
        
        metrics = avaliar_clustering(dados_pca, rotulos_spectral, classes_numericas)
        if metrics:
            resultados.append({
                'Algoritmo': f'Spectral',
                'Config': f'k={k}',
                **metrics
            })
    except:
        continue

# 10. Análise de resultados
if resultados:
    df_resultados = pd.DataFrame(resultados)
    
    # Calcular score composto (maximizar Silhouette e F1, minimizar Davies-Bouldin)
    df_resultados['Score_Composto'] = (
        df_resultados['Silhouette'] + 
        df_resultados['F1_Score'] + 
        (1 - df_resultados['Davies_Bouldin']) / 2  # Normalizar Davies-Bouldin
    )
    
    print(f"\n8. RESULTADOS OBTIDOS ({len(df_resultados)} configurações):")
    
    # Melhores por algoritmo
    print("\n   🏆 MELHORES CONFIGURAÇÕES POR ALGORITMO:")
    melhores_por_algoritmo = df_resultados.loc[df_resultados.groupby('Algoritmo')['Score_Composto'].idxmax()]
    print(melhores_por_algoritmo[['Algoritmo', 'Config', 'F1_Score', 'Silhouette', 'N_Clusters_Eff']].round(4))
    
    # Top 10 geral
    print(f"\n   📈 TOP 10 CONFIGURAÇÕES GERAIS:")
    top_10 = df_resultados.nlargest(10, 'Score_Composto')[
        ['Algoritmo', 'Config', 'F1_Score', 'Silhouette', 'Davies_Bouldin', 'Calinski_Harabasz', 'N_Clusters_Eff', 'Score_Composto']
    ].round(4)
    print(top_10)
    
    # Melhor algoritmo geral
    melhor_idx = df_resultados['Score_Composto'].idxmax()
    melhor_resultado = df_resultados.loc[melhor_idx]
    
    print(f"\n🎉 MELHOR ALGORITMO ENCONTRADO:")
    print(f"   Algoritmo: {melhor_resultado['Algoritmo']}")
    print(f"   Configuração: {melhor_resultado['Config']}")
    print(f"   F1-Score: {melhor_resultado['F1_Score']:.4f}")
    print(f"   Silhouette Score: {melhor_resultado['Silhouette']:.4f}")
    print(f"   Davies-Bouldin: {melhor_resultado['Davies_Bouldin']:.4f}")
    print(f"   Calinski-Harabasz: {melhor_resultado['Calinski_Harabasz']:.1f}")
    print(f"   Número de Clusters: {melhor_resultado['N_Clusters_Eff']}")
    print(f"   Score Composto: {melhor_resultado['Score_Composto']:.4f}")
    
    # 11. Visualizações completas
    print("\n9. CRIANDO VISUALIZAÇÕES COMPLETAS...")
    
    plt.style.use('default')
    fig = plt.figure(figsize=(20, 16))
    
    # Gráfico 1: Variância explicada pelo PCA
    plt.subplot(3, 3, 1)
    variancia_acumulada = np.cumsum(pca.explained_variance_ratio_)
    plt.plot(range(1, len(variancia_acumulada) + 1), variancia_acumulada, 'b-', linewidth=2)
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95% variância')
    plt.xlabel('Número de Componentes PCA')
    plt.ylabel('Variância Explicada Acumulada')
    plt.title('Variância Explicada pelo PCA')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Gráfico 2: Comparação F1-Score por algoritmo
    plt.subplot(3, 3, 2)
    for algoritmo in df_resultados['Algoritmo'].unique():
        dados_algo = df_resultados[df_resultados['Algoritmo'] == algoritmo]
        plt.scatter(dados_algo['N_Clusters_Eff'], dados_algo['F1_Score'], 
                   label=algoritmo, s=60, alpha=0.7)
    
    plt.xlabel('Número de Clusters')
    plt.ylabel('F1-Score')
    plt.title('F1-Score vs Número de Clusters')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Gráfico 3: Comparação Silhouette Score
    plt.subplot(3, 3, 3)
    for algoritmo in df_resultados['Algoritmo'].unique():
        dados_algo = df_resultados[df_resultados['Algoritmo'] == algoritmo]
        plt.scatter(dados_algo['N_Clusters_Eff'], dados_algo['Silhouette'], 
                   label=algoritmo, s=60, alpha=0.7)
    
    plt.xlabel('Número de Clusters')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs Número de Clusters')
    plt.grid(True, alpha=0.3)
    
    # Gráfico 4: Heatmap de correlação entre métricas
    plt.subplot(3, 3, 4)
    metricas_corr = df_resultados[['F1_Score', 'Silhouette', 'Davies_Bouldin', 'Calinski_Harabasz', 'N_Clusters_Eff']].corr()
    sns.heatmap(metricas_corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Correlação entre Métricas de Avaliação')
    
    # Gráfico 5: PCA - Classes Reais
    plt.subplot(3, 3, 5)
    scatter1 = plt.scatter(dados_pca[:, 0], dados_pca[:, 1], c=classes_numericas, 
                          cmap='tab20', alpha=0.7, s=30)
    plt.xlabel('PC1 ({:.1f}% var)'.format(pca.explained_variance_ratio_[0]*100))
    plt.ylabel('PC2 ({:.1f}% var)'.format(pca.explained_variance_ratio_[1]*100))
    plt.title('PCA - Classes Reais')
    plt.colorbar(scatter1, label='Classe Real')
    
    # Gráfico 6: PCA - Melhor Clustering
    plt.subplot(3, 3, 6)
    # Aplicar o melhor algoritmo
    if 'KMeans' in melhor_resultado['Algoritmo']:
        k = int(melhor_resultado['Config'].split('=')[1])
        melhor_modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
    elif 'Hierarchical' in melhor_resultado['Algoritmo']:
        k = int(melhor_resultado['Config'].split(',')[0].split('=')[1])
        linkage = melhor_resultado['Config'].split('linkage=')[1]
        melhor_modelo = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    else:
        # Usar KMeans como fallback
        melhor_modelo = KMeans(n_clusters=melhor_resultado['N_Clusters_Eff'], random_state=42, n_init=20)
    
    rotulos_melhor = melhor_modelo.fit_predict(dados_pca)
    scatter2 = plt.scatter(dados_pca[:, 0], dados_pca[:, 1], c=rotulos_melhor, 
                          cmap='tab20', alpha=0.7, s=30)
    plt.xlabel('PC1 ({:.1f}% var)'.format(pca.explained_variance_ratio_[0]*100))
    plt.ylabel('PC2 ({:.1f}% var)'.format(pca.explained_variance_ratio_[1]*100))
    plt.title(f'PCA - {melhor_resultado["Algoritmo"]}')
    plt.colorbar(scatter2, label='Cluster')
    
    # Gráfico 7: Distribuição de métricas
    plt.subplot(3, 3, 7)
    metricas_plot = df_resultados[['F1_Score', 'Silhouette']].melt()
    sns.boxplot(data=metricas_plot, x='variable', y='value')
    plt.title('Distribuição das Métricas Principais')
    plt.xticks(rotation=45)
    
    # Gráfico 8: Score Composto por Algoritmo
    plt.subplot(3, 3, 8)
    sns.boxplot(data=df_resultados, x='Algoritmo', y='Score_Composto')
    plt.title('Score Composto por Algoritmo')
    plt.xticks(rotation=45)
    
    # Gráfico 9: Relação F1-Score vs Silhouette
    plt.subplot(3, 3, 9)
    for algoritmo in df_resultados['Algoritmo'].unique():
        dados_algo = df_resultados[df_resultados['Algoritmo'] == algoritmo]
        plt.scatter(dados_algo['F1_Score'], dados_algo['Silhouette'], 
                   label=algoritmo, s=50, alpha=0.7)
    
    plt.xlabel('F1-Score')
    plt.ylabel('Silhouette Score')
    plt.title('Relação F1-Score vs Silhouette')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('resultados_completos_finais.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 12. Análise Final Detalhada
    print("\n10. ANÁLISE FINAL DETALHADA:")
    print(f"   📊 Sequências analisadas: {num_sequencias}")
    print(f"   🎯 Características 2X2 extraídas: {matriz_filtrada.shape[1]}")
    print(f"   📈 Componentes PCA utilizados: {n_componentes}")
    print(f"   🔬 Configurações testadas: {len(df_resultados)}")
    print(f"   🏅 Algoritmo recomendado: {melhor_resultado['Algoritmo']}")
    print(f"   ⚙️  Melhor configuração: {melhor_resultado['Config']}")
    print(f"   ⭐ F1-Score alcançado: {melhor_resultado['F1_Score']:.4f}")
    print(f"   📏 Silhouette Score: {melhor_resultado['Silhouette']:.4f}")
    
    # Análise de consistência
    f1_mean = df_resultados['F1_Score'].mean()
    silhouette_mean = df_resultados['Silhouette'].mean()
    
    print(f"\n   📊 ANÁLISE DE CONSISTÊNCIA:")
    print(f"     F1-Score médio: {f1_mean:.4f}")
    print(f"     Silhouette médio: {silhouette_mean:.4f}")
    print(f"     Melhor F1-Score é {melhor_resultado['F1_Score']/f1_mean:.2f}x a média")
    print(f"     Melhor Silhouette é {melhor_resultado['Silhouette']/silhouette_mean:.2f}x a média")
    
    print(f"\n🎉 TRABALHO CONCLUÍDO COM SUCESSO!")
    print(f"📁 Resultados salvos em: resultados_completos_finais.png")
    
else:
    print("❌ Nenhum resultado válido de clustering obtido")
    print("   Possíveis causas:")
    print("   - Matriz de características muito esparsa")
    print("   - Problema na extração dos pares 2X2")
    print("   - Dados não separáveis em clusters")

print("\n" + "="*60)
print("RESUMO DA METODOLOGIA IMPLEMENTADA:")
print("1. ✅ Extração: Kmer 2X2 CORRETO (AA_X_BB)")
print("2. ✅ Características: Matriz binária de presença/ausência") 
print("3. ✅ Redução: PCA com seleção automática de componentes")
print("4. ✅ Clustering: 4 algoritmos (K-Means, Hierarchical, DBSCAN, Spectral)")
print("5. ✅ Avaliação: 4 métricas internas + F1-Score + Score Composto")
print("6. ✅ Otimização: Busca abrangente de parâmetros")
print("7. ✅ Visualização: 9 gráficos de análise completa")
print("="*60)