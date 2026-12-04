# Explicando Expected Goals para mejorar la calidad de los tiros

**Pedro Meseguer Torregrosa** · Proyecto final de XAI

La memoria completa está en [`memoria_proyecto_xai.pdf`](memoria_proyecto_xai.pdf).

## Introducción

Para un tiro en fútbol, que se describe con la información disponible en el momento del disparo
(posición, tipo de jugada o posiciones de los demás jugadores), calculamos la probabilidad de que se
convierta en gol, lo que es una tarea de clasificación binaria probabilística. Por esta razón, el
log-loss es la métrica principal, mientras que como métricas secundarias usamos el ROC-AUC o las
curvas de calibración.

Los equipos técnicos y los analistas de rendimiento de los equipos utilizan los xG (Expected Goals)
para determinar qué disparos deben ser mejorados o evitados en sus entrenamientos.

## Datos

Para este proyecto se va a usar el dataset de "StatsBomb Open Data", descargado con statsbombpy, que
es libre para investigación y uso no comercial. En cada acción de tiro se incluye un freeze-frame que
incluye la posición de todos los jugadores visibles en el momento en que se produjo el tiro.

Cabe recalcar que se ha utilizado sólo los tiros de fútbol masculino, que contienen 2488 partidos.
Las competiciones femeninas se excluyen a propósito. Se omiten los penaltis (ya que su xG es
constante) y los disparos que no incluyen un freeze-frame. Los datos se distribuyen en tres grupos,
entrenamiento (42848 tiros, 1742 partidos), validación (9288 tiros, 373 partidos) y test (9040 tiros,
373 partidos). Con esto cada partido solo aparece en uno de los 3 grupos.

## Modelos y técnicas de explicabilidad

Los modelos usados como referencia son una tasa base (una constante), el modelo de xG clásico (una
regresión logística que incluye distancia y ángulo) y, únicamente como referencia externa, el xG
dado por StatsBomb. Los clasificadores XGBoost son los modelos principales para las 3 versiones v0,
v1 y v2.

| Ámbito | Técnica |
|---|---|
| Global | TreeSHAP, importancia por permutación agrupada, ALE frente a PDP |
| Local | Waterfall de SHAP, LIME, DiCE y mapa contrafactual |
| Validez | Aleatorización de etiquetas, ROAR |

| Modelo | Log-loss | Brier | AUC |
|---|---|---|---|
| Constante (tasa base) | 0,3251 | 0,0900 | 0,500 |
| Logística (dist.+ángulo) | 0,2880 | 0,0821 | 0,748 |
| xG de StatsBomb (ref.) | 0,2549 | 0,0723 | 0,817 |
| XGB v0 (con fuga) | 0,0151 | 0,0039 | 1,000 |
| XGB v1 (limpio) | 0,2657 | 0,0760 | 0,798 |
| XGB v2 (+ freeze-frame) | 0,2563 | 0,0731 | 0,815 |

## Conclusiones

Durante este proyecto, hemos visto cómo las explicaciones han hecho tres cosas que no hizo ninguna
métrica. Lo primero, destaparon un modelo con fuga y una puntuación casi perfecta. También
identificaron el contexto defensivo que faltaba y que hizo que el modelo alcanzara el nivel de una
referencia comercial y, por último, tras ser limitados a cambios que son físicamente factibles, se
transformaron en consejos de tiro específicos:

- Disparar menos desde la frontal.
- Los centros que buscan la cabeza valen menos de lo que parece.
- Evaluar las transiciones basándose en las circunstancias que generan, no en la etiqueta de
  "contraataque".
- Valorar la línea de tiro libre por encima de unos metros.

## Estructura del repositorio

```
memoria_proyecto_xai.pdf  memoria del proyecto
src/xgxai/                código: datos, variables, partición, modelos, evaluación y XAI
scripts/01-04             descarga, construcción del dataset, entrenamiento y explicaciones
notebooks/01-05           EDA, modelos y fuga, XAI, comprobaciones de validez y conclusiones
data/processed/           dataset de tiros ya procesado (shots.parquet) y predicciones
models/                   modelos entrenados (logreg, XGBoost v0, v1 y v2)
results/, reports/figures resultados (tablas CSV/JSON) y figuras
tests/                    tests unitarios (pytest)
```

## Cómo ejecutarlo

El dataset procesado y los modelos entrenados están incluidos, así que los notebooks se pueden
ejecutar directamente, sin descargar ni reentrenar nada.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m pytest                        # tests unitarios
jupyter notebook notebooks/             # abrir y ejecutar los notebooks 01-05
```

Para reproducir todo desde cero (los datos en bruto de StatsBomb no se incluyen por su tamaño):

```bash
python scripts/01_download.py           # descarga StatsBomb Open Data a data/raw/ (varias horas)
python scripts/02_build_dataset.py      # -> data/processed/shots.parquet
python scripts/03_train.py              # entrenamiento con Optuna (--trials 5 para una prueba rápida)
python scripts/04_explain.py            # -> results/ y reports/figures/
```

Semilla fija (42) en todo el proyecto.
