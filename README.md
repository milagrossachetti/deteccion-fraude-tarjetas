# Detección de fraude con tarjetas de crédito

**2do Parcial · Introducción al Análisis de Datos · UTN FRT · ISI 2026**

El modelo ganador es **XGBoost con pesos de clase (`scale_pos_weight`) y umbral de decisión ajustado a 0,75**. En el set de prueba detectó 71 de los 95 fraudes (recall 74,7 %) con una sola falsa alarma entre 56.651 compras legítimas (precision 98,6 %), con F1 0,850 y AUPRC 0,816. Todos los experimentos están registrados con MLflow en DagsHub.

| Recurso | Link |
| --- | --- |
| Notebook en Google Colab | [Credit Card - con MLflow (DagsHub)](https://colab.research.google.com/drive/1WoWnUpxl12gUa5RACppSfP_fuXWxSJ29) |
| Notebook en este repositorio | [`notebook/credit_card_fraude_mlflow.ipynb`](notebook/credit_card_fraude_mlflow.ipynb) |
| Experimentos MLflow (DagsHub) | [milagrossachetti/fraude-2do-parcial](https://dagshub.com/milagrossachetti/fraude-2do-parcial.mlflow/#/experiments/0) |
| Dataset | [Credit Card Fraud Detection (Kaggle, ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |

## El problema

El banco (stakeholder) necesita un modelo que, ante una compra nueva con tarjeta, decida si es legítima o fraude. El dataset tiene **284.807 transacciones** de dos días de septiembre de 2013 hechas por titulares europeos, con 31 columnas:

- `V1` a `V28`: componentes principales (PCA) de las variables originales, anonimizadas por confidencialidad.
- `Time`: segundos desde la primera transacción.
- `Amount`: monto de la compra.
- `Class`: 1 = fraude, 0 = legítima.

La dificultad central es el **desbalance extremo**: solo 492 transacciones (0,17 %) son fraude, una cada 578. Un modelo que diga siempre "no es fraude" acierta el 99,83 % y no detecta ninguno, así que **accuracy no sirve como métrica**. Se evalúa con AUPRC (área bajo la curva precision-recall), F1, precision, recall y la matriz de confusión.

## Pasos para llegar a la solución

### 1. Diagnóstico del dataset crudo

Sin valores nulos, pero con cuatro problemas a resolver antes de modelar:

- 1.081 filas duplicadas exactas (19 de fraude), que podían filtrarse entre entrenamiento y prueba.
- Desbalance 1:578.
- Escalas incompatibles: `Time` (desvío 47.488) y `Amount` (desvío 250, máximo 25.691) frente a `V1`–`V28` (desvío entre 0,33 y 1,96).
- `Amount` está explicada en un 91,75 % por las componentes V (VIF = 12,12).

### 2. Preprocesamiento sin fuga de datos

1. Se eliminan los duplicados: quedan **283.726 transacciones** (473 fraudes, 0,167 %).
2. Los outliers **no** se eliminan: los valores extremos de las componentes V son justamente la señal del fraude.
3. Partición **80/20 estratificada** (`stratify=y`, `random_state=42`): 226.980 filas de entrenamiento y 56.746 de prueba, con la misma proporción de fraudes.
4. `RobustScaler` solo sobre `Time` y `Amount`, ajustado en train y aplicado en test. `V1`–`V28` no se reescalan para respetar la jerarquía de varianzas del PCA.
5. Una auditoría con `assert` verifica que no haya nulos, que la proporción de fraude coincida y que no haya fuga de datos.

### 3. Señal predictiva

Con información mutua y ANOVA F sobre train, las componentes con más señal son **V17, V14, V12, V10, V16, V11, V3, V7, V4 y V18**. Como componentes "tardías" del PCA (V14, V16, V17 y V18) concentran la señal, se conservan todas las variables.

### 4. Comparación de modelos con validación cruzada

Todos los modelos se evalúan con `StratifiedKFold` de 5 pliegues sobre train, con umbral 0,5 salvo que se indique otra cosa.

| Fase | Modelo | AUPRC | F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Baseline | Regresión logística (`class_weight="balanced"`) | 0,738 | 0,114 | 0,061 | 0,918 |
| Baseline | Árbol de decisión (profundidad 6, balanceado) | 0,369 | 0,129 | 0,070 | 0,831 |
| Ensamble | Random Forest (150 árboles, balanceado) | 0,823 | 0,836 | 0,879 | 0,799 |
| Ensamble | XGBoost (`scale_pos_weight`) | 0,848 | 0,813 | 0,792 | 0,839 |
| Remuestreo | SMOTE (0,2) + XGBoost | 0,838 | 0,746 | 0,677 | 0,836 |
| Remuestreo | Undersampling (0,2) + XGBoost | 0,769 | 0,402 | 0,262 | 0,876 |
| Optimización | XGBoost ajustado + umbral 0,75 (out-of-fold) | **0,854** | **0,869** | **0,941** | **0,807** |

- **Baseline**: la regresión logística detecta muchos fraudes, pero genera unas 5.400 falsas alarmas (precision del 6 %).
- **Ensambles**: los dos superan con claridad al baseline. Gana XGBoost por AUPRC (0,848 contra 0,823 de Random Forest); compensa el desbalance con `scale_pos_weight`.
- **Remuestreo**: SMOTE y undersampling, aplicados dentro de cada pliegue con un pipeline de `imblearn`, no mejoran a XGBoost con pesos de clase, así que se descartan.
- **Optimización**: `RandomizedSearchCV` con `scoring="average_precision"`. Mejores hiperparámetros: `n_estimators=250`, `max_depth=7`, `learning_rate=0.04`, `subsample=0.9`, `colsample_bytree=0.85`, `min_child_weight=1`, `scale_pos_weight=15`.
- **Umbral**: con las probabilidades out-of-fold se elige el umbral que maximiza F1, **0,75** en lugar de 0,5.

### 5. Evaluación final en test

El modelo final se entrena con todo el set de entrenamiento y se evalúa **una sola vez** en el 20 % de prueba (56.746 transacciones, 95 fraudes), con el umbral 0,75. El notebook incluye además las curvas precision-recall y ROC, la importancia por permutación y un bootstrap de 1.000 remuestreos para medir la incertidumbre:

| Métrica en test | Valor | Intervalo de confianza 95 % |
| --- | --- | --- |
| AUPRC | 0,816 | 0,734 – 0,890 |
| F1 | 0,850 | 0,788 – 0,902 |
| Precision | 0,986 | |
| Recall | 0,747 | 0,660 – 0,828 |

| | Real: fraude | Real: legítima |
| --- | --- | --- |
| **Predicho: fraude** | 71 (fraudes detectados) | 1 (falsa alarma) |
| **Predicho: legítima** | 24 (fraudes no detectados) | 56.650 |

Los 24 fraudes que se escapan son compras de monto bajo (mediana 2,99) cuyas componentes V14, V17 y V10 se parecen a las de una compra normal, por eso el modelo les asigna una probabilidad muy baja.

### 6. Registro con MLflow

La Fase 7 conecta MLflow al repositorio de DagsHub con `dagshub.init(..., mlflow=True)` y registra en el experimento `fraude-2do-parcial`:

- Un run por cada modelo comparado, con AUPRC, F1, precision, recall y matriz de confusión.
- Un run del ganador con sus hiperparámetros, el umbral, las métricas en test, el modelo entrenado y el panel de evaluación.

## Solución

**XGBoost con `scale_pos_weight=15`, 250 árboles de profundidad 7, `learning_rate=0.04` y umbral de decisión 0,75.**

| Métrica | Validación cruzada (train) | Test |
| --- | --- | --- |
| AUPRC | 0,854 | 0,816 |
| F1 | 0,869 | 0,850 |
| Precision | 0,941 | 0,986 |
| Recall | 0,807 | 0,747 |

En términos del negocio: de cada 100 fraudes el modelo detecta unos 75, y prácticamente todas sus alertas son fraudes reales (71 de 72 en test).

## Conclusión

- Con un desbalance de 1:578, accuracy es engañosa. Elegir el modelo por AUPRC y F1 permitió comparar los algoritmos según lo que le importa al banco: detectar fraudes sin llenar de falsas alarmas al equipo que las revisa.
- XGBoost con pesos de clase superó a la regresión logística (AUPRC de 0,738 a 0,855) y al árbol de decisión. Compensar el desbalance con pesos funcionó mejor que generar fraudes sintéticos con SMOTE o descartar transacciones legítimas con undersampling.
- Ajustar el umbral fue clave: con 0,75 en lugar de 0,5 el modelo casi no genera falsas alarmas (1 en todo el set de prueba). El umbral es una decisión de negocio: si el banco prefiere no dejar pasar fraudes aunque haya más alertas para revisar, se puede bajar para subir el recall.
- El resultado en test es consistente con la validación cruzada (F1 0,850 contra 0,869), así que el modelo generaliza sin sobreajuste. Con solo 95 fraudes en test hay incertidumbre (recall entre 66 % y 83 % con 95 % de confianza). Más datos de fraude, o variables sin anonimizar, permitirían detectar los fraudes de monto bajo que hoy se escapan.

## Cómo reproducirlo

1. Abrir el [notebook en Colab](https://colab.research.google.com/drive/1WoWnUpxl12gUa5RACppSfP_fuXWxSJ29). El dataset se descarga solo con `kagglehub`.
2. En la celda de la Fase 7, `repo_name` apunta al repositorio de DagsHub `fraude-2do-parcial`.
3. **Entorno de ejecución → Ejecutar todas**. Al llegar a `dagshub.init`, autorizar la cuenta de DagsHub con el link que aparece.

Librerías: pandas, numpy, matplotlib, scikit-learn, imbalanced-learn, xgboost, mlflow y dagshub.
