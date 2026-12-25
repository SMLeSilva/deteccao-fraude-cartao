# Detecção de fraude em cartão de crédito

Modelos de machine learning em Python para encontrar fraudes em transações reais de cartão, do tratamento dos dados à explicação das decisões. Projeto feito para o desafio "Detecção de Anomalias em Transações em Python", da [DIO](https://www.dio.me/).

- **Notebook com as saídas salvas:** [deteccao-fraude-cartao.ipynb](deteccao-fraude-cartao.ipynb)
- **No Kaggle:** [smlesilva/deteccao-de-fraude-em-cartao-de-credito](https://www.kaggle.com/code/smlesilva/deteccao-de-fraude-em-cartao-de-credito)

## Resultado

O modelo final é um **XGBoost com limiar de 0,04**. No conjunto de teste, que não participou de nenhuma escolha:

| | |
|---|---|
| Fraudes encontradas | **78 de 95** (recall 0,821) |
| Alarmes falsos | **26** em 56.651 transações normais |
| Precisão | 0,750 |
| F1 | 0,784 |

Com a hipótese de custo descrita abaixo, o prejuízo estimado no teste cai de 14.766 para 3.463 (76,5% menor).

![Matriz de confusão no teste](imagens/matriz-confusao.png)

## O problema

A base tem 284.807 transações, e só 492 são fraude (0,173%). Um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia e encontra zero fraudes**. Por isso, a acurácia não serve para comparar modelos aqui. O que importa é a classe de fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo.
- **F1:** equilíbrio entre as duas.
- **Precisão média:** resumo da curva de precisão e recall, sem depender de um limiar.

## Preparação dos dados

1. **Transações repetidas removidas:** eram 1.081, incluindo 19 fraudes. Se ficassem, a mesma linha poderia cair no treino e no teste. Restaram 283.726 transações e 473 fraudes.
2. **Log do valor** (`np.log1p`), para reduzir o peso dos valores muito altos.
3. **Separação estratificada** em treino (60%), validação (20%) e teste (20%).
4. **Padronização dentro do `Pipeline`**, calculada só com o treino.

## Comparação entre os modelos

Classe de fraude no conjunto de teste, com limiar de 0,5:

| Modelo | Recall | Precisão | F1 | Precisão média | Fraudes perdidas | Alarmes falsos |
|---|---|---|---|---|---|---|
| Regressão logística | 0,874 | 0,050 | 0,094 | 0,684 | 12 | 1.585 |
| Random Forest | 0,705 | 0,971 | 0,817 | 0,811 | 28 | 2 |
| XGBoost | 0,768 | 0,961 | 0,854 | 0,824 | 22 | 3 |
| XGBoost ajustado | 0,747 | 0,960 | 0,840 | 0,841 | 24 | 3 |
| **XGBoost ajustado, limiar 0,04** | **0,821** | **0,750** | **0,784** | **0,841** | **17** | **26** |

A regressão logística tem o maior recall, mas com 1.585 alarmes falsos: de cada 20 alertas, só 1 é fraude. Pela curva ROC ela pareceria a melhor na validação (AUC de 0,980). A curva de precisão e recall mostra o contrário.

![Curvas ROC e de precisão e recall](imagens/curvas-roc-precisao-recall.png)

### Balanceamento

O mesmo XGBoost, na validação, com limiar de 0,5:

| Estratégia | Recall | Precisão | Precisão média | Alarmes falsos |
|---|---|---|---|---|
| Peso na classe | 0,851 | 0,930 | 0,888 | 6 |
| Sem tratamento | 0,819 | 0,975 | 0,888 | 2 |
| Undersampling 1:10 | 0,883 | 0,474 | 0,774 | 92 |
| Oversampling 1:10 | 0,851 | 0,930 | 0,889 | 6 |

O undersampling encontra mais fraudes, mas multiplica os alarmes falsos, porque descarta quase todas as transações normais do treino. Peso e oversampling empataram.

## Limiar de decisão

O limiar foi escolhido pelo **custo do erro**, na validação:

- Uma **fraude perdida** custa o valor da transação.
- Um **alarme falso** custa 5 unidades monetárias. Esse valor é uma hipótese.

O menor custo ficou no limiar de **0,04**. No teste, em relação ao limiar de 0,5, isso significou encontrar 7 fraudes a mais em troca de 23 alarmes falsos a mais.

![Métricas e custo por limiar](imagens/limiar-e-custo.png)

A escolha depende da hipótese: testando alarmes de 1, 5 e 10 unidades, o melhor limiar continua em 0,04. Com 25 e 50, sobe para 0,64.

## O que o SHAP mostrou

As variáveis de maior impacto foram **V14**, **V4**, **V12**, **V10** e **V8**. Valores baixos de V14, V12 e V10 empurram a previsão para fraude, assim como valores altos de V4.

![Impacto das variáveis](imagens/shap-variaveis.png)

Um caso específico: uma fraude de 118,30 que o modelo marcou com probabilidade próxima de 100%. V14 foi a variável que mais pesou, com cerca de um terço do empurrão.

![Fraude explicada](imagens/shap-fraude-explicada.png)

`V1` a `V28` são componentes de PCA, criados para proteger a privacidade. Dá para saber qual componente pesou, mas não o que ele representa.

## O que mudou em relação à aula

- **Transações repetidas:** removidas antes da separação, para não vazar informação do treino para o teste.
- **Três conjuntos de dados:** o limiar é escolhido na validação, e o teste só é usado no final.
- **Limiar pelo custo:** em vez de fixar 0,3, o notebook compara o custo de 99 limiares.
- **Busca de hiperparâmetros pela precisão média:** com recall puro, a busca pode premiar um modelo que marca quase tudo como fraude.
- **Undersampling e oversampling** comparados com o peso na classe.
- **Margem de erro:** intervalo calculado com 1.000 reamostragens do teste.

## Limitações

- **Poucas fraudes no teste.** Com 95 casos, o recall real pode estar entre 0,74 e 0,90 (intervalo de 95%).
- **A validação foi otimista.** O recall era 0,883 na validação e caiu para 0,821 no teste.
- **O custo depende de poucas transações.** Uma única fraude de valor alto muda bastante a curva, então o limiar deveria ser revisto com mais dados.
- **A separação é aleatória.** Em produção, o certo seria treinar no passado e testar no futuro.

## Como rodar

O notebook lê a base direto do link e não precisa baixar nada antes. O arquivo de dados não está no repositório porque passa do limite de 100 MB do GitHub.

```bash
pip install jupyter pandas numpy matplotlib scikit-learn xgboost shap
jupyter notebook deteccao-fraude-cartao.ipynb
```

No Kaggle, a execução completa levou cerca de 4 minutos, sem GPU.
