# Detección de fraude con tarjetas de crédito

**2do Parcial · Introducción al Análisis de Datos · UTN FRT · ISI 2026**

El modelo ganador es **XGBoost con pesos de clase (`scale_pos_weight`)**. En la versión original su umbral de decisión (0,75) se eligió para maximizar F1: en el set de prueba detectó 71 de los 95 fraudes (recall 74,7 %) con una sola falsa alarma entre 56.651 compras legítimas (precision 98,6 %), con F1 0,850 y AUPRC 0,816.

Después se agregaron cuatro mejoras (fases 8 a 12 del notebook): umbral elegido por costo, ponderación por monto, más modelos (LightGBM, CatBoost, un ensamble y detección de anomalías) y calibración de probabilidades. **El modelo ganador sigue siendo el mismo XGBoost; lo que cambia es la regla de decisión.** Con el umbral que minimiza el costo esperado (0,18), en test detecta 74 de 95 fraudes con 9 falsas alarmas, y el costo para el banco baja de 4.412 € a 4.208 € (ahorro del 71,5 % de la pérdida por fraude, contra 70,1 %). Todos los experimentos están registrados con MLflow en DagsHub.

| Recurso | Link |
| --- | --- |
| Notebook en Google Colab (fases 1 a 12, con las mejoras) | [Credit Card - con MLflow (DagsHub) - mejoras](https://colab.research.google.com/drive/1CoYwuuJE6x5HkK_mXB5XB4KyI-3oExGG) |
| Notebook en Google Colab (versión original, fases 1 a 7) | [Credit Card - con MLflow (DagsHub)](https://colab.research.google.com/drive/1WoWnUpxl12gUa5RACppSfP_fuXWxSJ29) |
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

### 7. Mejoras (fases 8 a 12)

Las fases nuevas no modifican ninguna variable de las anteriores. Todas las decisiones (umbral, modelo, calibración y regla) se toman con predicciones **out-of-fold** (OOF) sobre train, con los mismos 5 pliegues, y el test se usa una sola vez al final.

#### Costo del error (mejora 1)

F1 trata igual a un fraude no detectado que a una falsa alarma, pero para el banco no cuestan lo mismo. Se usa el esquema de detección de fraude sensible al costo (Correa Bahnsen et al., 2014):

| Resultado | Costo | Justificación |
| --- | --- | --- |
| Fraude no detectado (FN) | monto de la transacción | El banco devuelve el dinero al titular por el contracargo. |
| Alerta (VP o FP) | costo de revisión `C_rev` = 5 € | Un analista revisa la alerta y se contacta al cliente. |
| Legítima sin alerta (VN) | 0 | |

`C_rev = 5 €` es un supuesto, así que se repite el cálculo con 1, 2,5, 10 y 25 €. El **ahorro** es la parte de la pérdida sin modelo (todos los fraudes pasan) que el modelo evita.

Con las probabilidades OOF del XGBoost de la Fase 5, el umbral de mínimo costo es **0,18** en lugar de 0,75. La curva de costo es casi plana entre 0,1 y 0,75 y sube rápido por encima de 0,8: bajar el umbral agrega pocas falsas alarmas (de 5 € cada una) y recupera fraudes que valen mucho más.

| XGBoost de la Fase 5 | Conjunto | VP | FP | FN | Precision | Recall | Costo | Ahorro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Umbral F1 (0,75) | OOF train | 305 | 19 | 73 | 0,941 | 0,807 | 13.149 € | 70,0 % |
| Umbral por costo (0,18) | OOF train | 317 | 49 | 61 | 0,866 | 0,839 | 12.523 € | 71,4 % |
| Umbral F1 (0,75) | Test | 71 | 1 | 24 | 0,986 | 0,747 | 4.412 € | 70,1 % |
| Umbral por costo (0,18) | Test | 74 | 9 | 21 | 0,892 | 0,779 | 4.208 € | 71,5 % |

Sensibilidad: con `C_rev` de 1 o 2,5 € conviene un umbral muy bajo (0,006, unas 900 alertas); con 5 o 10 € el umbral óptimo es 0,18; con 25 € vuelve a 0,81, cerca del umbral F1.

#### Ponderar los fraudes por monto (mejora 2)

Se reentrenó el mismo XGBoost con `sample_weight` proporcional al monto del fraude, en dos variantes: logarítmica y lineal (recortada entre 0,1 y 10). El peso medio de los fraudes se mantiene en 1, así que no cambia el balance entre clases.

| Modelo (OOF, umbral de mínimo costo) | AUPRC | VP | FP | Monto detectado | Costo |
| --- | --- | --- | --- | --- | --- |
| XGBoost sin ponderar | 0,854 | 317 | 49 | 75,6 % | 12.523 € |
| Ponderado por monto (log) | 0,850 | 317 | 45 | 75,6 % | 12.492 € |
| Ponderado por monto (lineal) | 0,850 | 322 | 179 | 77,9 % | 12.170 € |

Ponderar por monto casi no cambia nada. La variante lineal detecta un poco más de dinero, pero a cambio de casi 4 veces más falsas alarmas, y en test termina con un costo mayor que el XGBoost sin ponderar (4.407 € contra 4.208 €).

#### Más modelos y detección de anomalías (mejora 5)

| Modelo | AUPRC OOF | Costo OOF | AUPRC test | VP / FP test | Costo test |
| --- | --- | --- | --- | --- | --- |
| XGBoost ajustado (Fase 5) | **0,854** | 12.523 € | 0,816 | 74 / 9 | 4.208 € |
| LightGBM | 0,829 | 12.524 € | 0,802 | 75 / 26 | 4.302 € |
| CatBoost | 0,841 | 12.489 € | 0,819 | 75 / 21 | 4.270 € |
| Ensamble XGB + LGBM + CatBoost (promedio) | 0,851 | 12.475 € | **0,824** | 73 / 4 | **4.178 €** |
| Isolation Forest (no supervisado) | 0,124 | 28.341 € | 0,104 | 56 / 750 | 9.506 € |
| K-Means, distancia al centroide (no supervisado) | 0,121 | 30.820 € | 0,106 | 71 / 1.199 | 10.471 € |

- LightGBM y CatBoost, sin ajuste de hiperparámetros, quedan apenas por debajo de XGBoost.
- El ensamble es el que mejor anda en test (AUPRC 0,824, 4 falsas alarmas, el menor costo), pero en OOF la diferencia con XGBoost es de 48 € sobre 12.500 (0,4 %) y necesita entrenar y mantener tres modelos.
- Los métodos no supervisados tienen un AUPRC de 0,12: sin la etiqueta, gran parte de los fraudes no se ven como anomalías, y muchas compras legítimas inusuales sí. Muestran cuánto valen las etiquetas de fraude.

#### Calibración (mejora 7)

Se calibró el modelo de menor costo OOF de la Fase 10 (XGBoost ponderado por monto, lineal).

| Calibración (OOF) | Brier | Log loss | Prob. media predicha | Tasa real |
| --- | --- | --- | --- | --- |
| Sin calibrar | 0,000377 | 0,00248 | 0,00158 | 0,00167 |
| Platt | 0,000376 | 0,00243 | 0,00168 | 0,00167 |
| Isotónica | 0,000385 | 0,00262 | 0,00167 | 0,00167 |

El modelo ya estaba bien calibrado: la probabilidad media predicha coincide con la tasa real de fraude, y Platt mejora el Brier solo en la sexta cifra decimal. La isotónica empeora un poco porque, con solo 378 fraudes, sobreajusta.

Con probabilidades calibradas se probó también una regla de decisión **caso por caso**: alertar cuando `p × monto > 5 €` (la pérdida esperada supera el costo de revisarla). En OOF bajó el costo a 11.730 €, pero en test no generalizó: detectó solo 42 de 95 fraudes, con 73 falsas alarmas y un costo de 4.414 €, igual que el modelo original. La regla ignora a propósito los fraudes de monto bajo (no vale la pena revisarlos), y su ventaja en OOF dependía de unos pocos fraudes grandes.

#### Ganador después de las mejoras

La selección automática del notebook elige al candidato de menor costo OOF, y por eso el run `GANADOR MEJORAS` de DagsHub quedó como "XGBoost ponderado por monto (lineal) + regla de Bayes". Pero las diferencias de costo OOF entre los modelos supervisados con umbral fijo son menores al 3 % (de 12.170 € a 12.524 €), la regla de Bayes agrega otro 4 % (11.730 €), y ambas diferencias dependen de unos pocos fraudes de monto alto. No alcanzan para preferir un modelo más complejo. En test, esa combinación no mejora al original. Ante diferencias que están dentro del ruido, se elige la opción más simple que mejora de forma consistente en OOF y en test: **el mismo XGBoost con el umbral de mínimo costo (0,18)**.

Los 9 runs nuevos están en DagsHub con la etiqueta `grupo = mejoras`, con sus métricas OOF y de test (AUPRC, costo, ahorro, monto detectado, precision y recall).

## Solución

**XGBoost con `scale_pos_weight=15`, 250 árboles de profundidad 7 y `learning_rate=0.04`.** El umbral de decisión depende del objetivo del banco:

| Métrica en test | Umbral 0,75 (máximo F1) | Umbral 0,18 (mínimo costo) |
| --- | --- | --- |
| AUPRC | 0,816 | 0,816 |
| Fraudes detectados | 71 de 95 | 74 de 95 |
| Falsas alarmas | 1 | 9 |
| Precision | 0,986 | 0,892 |
| Recall | 0,747 | 0,779 |
| F1 | 0,850 | 0,831 |
| Monto de fraude perdido | 4.052 € | 3.793 € |
| Costo total (fraudes perdidos + 5 € por alerta) | 4.412 € | **4.208 €** |
| Ahorro sobre la pérdida sin modelo | 70,1 % | **71,5 %** |

Se recomienda el **umbral de mínimo costo (0,18)**, porque es la métrica que le importa al banco: a cambio de 8 falsas alarmas más para revisar, detecta 3 fraudes más y pierde 259 € menos.

En validación cruzada (train), el umbral 0,75 da AUPRC 0,854, F1 0,869, precision 0,941 y recall 0,807, y el umbral 0,18 da F1 0,852, precision 0,866 y recall 0,839.

## Conclusión

- Con un desbalance de 1:578, accuracy es engañosa. Elegir el modelo por AUPRC y F1 permitió comparar los algoritmos según lo que le importa al banco: detectar fraudes sin llenar de falsas alarmas al equipo que las revisa.
- XGBoost con pesos de clase superó a la regresión logística (AUPRC de 0,738 a 0,855) y al árbol de decisión. Compensar el desbalance con pesos funcionó mejor que generar fraudes sintéticos con SMOTE o descartar transacciones legítimas con undersampling.
- Ajustar el umbral fue clave: con 0,75 en lugar de 0,5 el modelo casi no genera falsas alarmas (1 en todo el set de prueba). El umbral es una decisión de negocio: si el banco prefiere no dejar pasar fraudes aunque haya más alertas para revisar, se puede bajar para subir el recall.
- Medir el error en euros cambió la decisión: el umbral que maximiza F1 (0,75) no es el que minimiza la pérdida (0,18). Con el umbral por costo el ahorro sube del 70,1 % al 71,5 % en test. Aun así, el resultado depende del costo de revisión supuesto (5 €), y el banco debería fijarlo con su dato real.
- Ponderar por monto, LightGBM, CatBoost y el ensamble dieron resultados muy parecidos a XGBoost (diferencias de costo OOF menores al 3 %). El ensamble fue el mejor en test, pero por un margen que no justifica mantener tres modelos. Los detectores de anomalías no supervisados (AUPRC 0,12) quedaron muy lejos: las etiquetas de fraude son lo que hace funcionar al modelo.
- Las probabilidades de XGBoost ya estaban casi calibradas (Brier 0,000377 sin calibrar contra 0,000376 con Platt). La regla de decisión caso por caso (`p × monto > costo de revisión`) es correcta en teoría, pero con solo 378 fraudes en train no generalizó. Haría falta más historia de fraudes para usarla.
- El resultado en test es consistente con la validación cruzada (F1 0,850 contra 0,869), así que el modelo generaliza sin sobreajuste. Con solo 95 fraudes en test hay incertidumbre (recall entre 66 % y 83 % con 95 % de confianza). Más datos de fraude, o variables sin anonimizar, permitirían detectar los fraudes de monto bajo que hoy se escapan.

## Cómo reproducirlo

1. Abrir el [notebook en Colab](https://colab.research.google.com/drive/1CoYwuuJE6x5HkK_mXB5XB4KyI-3oExGG). El dataset se descarga solo con `kagglehub`.
2. En la celda de la Fase 7, `repo_name` apunta al repositorio de DagsHub `fraude-2do-parcial`.
3. **Entorno de ejecución → Ejecutar todas**. Al llegar a `dagshub.init` (en la Fase 7 y en la última celda), autorizar la cuenta de DagsHub con el link que aparece. Todo el notebook tarda unos 20 a 30 minutos.

Librerías: pandas, numpy, matplotlib, scikit-learn, imbalanced-learn, xgboost, lightgbm, catboost, mlflow y dagshub.
