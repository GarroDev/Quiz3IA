# Quiz 3 - Gold Price History 1833-2026

Trabajo basado en el dataset de Kaggle:

```text
uzmaakhtar/gold-price-history-18332026
```

El dataset original completo queda guardado localmente en:

```text
quiz3/data/monthly.csv
```

Ese archivo tiene 2318 registros mensuales, desde `1833-01` hasta `2026-02`.
Tambien se conserva el archivo de caracteristicas avanzadas descargado de Kaggle:

```text
quiz3/data/gold_advanced_features.csv
```

El dataset maneja una serie historica mensual con columnas:

- `Date`: mes del registro.
- `Price`: precio del oro en USD.

## Puntos desarrollados

1. Regresion lineal simple: predice el precio del oro usando el precio del mes anterior.
2. Regresion logistica: clasifica si el precio subira el siguiente mes.
3. Red neuronal: predice el precio del siguiente mes usando tiempo, mes, precio anterior y retorno mensual.

## Aplicacion HTML

Abrir:

```text
quiz3/index.html
```

La pagina es interactiva: permite cambiar entradas, ejecutar los modelos, ver errores, matriz de confusion, precision y la tabla de datos usada. El punto 3 usa TensorFlow.js desde CDN y entrena una red neuronal densa en el navegador.

Para que el navegador pueda cargar `data/monthly.csv`, abre la pagina con un servidor local:

```powershell
cd quiz3
python -m http.server 8000
```

Luego entra a:

```text
http://localhost:8000
```

## Codigo Python

Ejecutar:

```powershell
python .\quiz3\quiz3.py
```

El script usa primero el dataset completo local `monthly.csv`. Si no existiera, intenta Kaggle. No hay datos quemados en el codigo.

## Notebook para Google Colab

Se incluye un notebook listo para subir a Colab:

```text
quiz3/quiz3_gold_colab.ipynb
```

Flujo recomendado para la entrega:

1. Subir `quiz3_gold_colab.ipynb` a Google Colab.
2. Ejecutar todas las celdas.
3. Cuando Colab pida archivo, subir `monthly.csv`.
4. Verificar que queden visibles los resultados de los tres puntos.
5. Compartir la URL del notebook ejecutado.

El notebook tambien genera una carpeta `app_html` con una aplicacion HTML para el punto 3, exportando el modelo de Keras a TensorFlow.js como en el tutorial.

Para usar Kaggle:

```powershell
pip install kagglehub[pandas-datasets]
python .\quiz3\quiz3.py
```

## Sustentacion

El caso analiza el precio historico del oro como una serie temporal. Para regresion se predice un valor continuo en USD; para clasificacion se convierte el problema en una decision binaria: si el precio sube o no sube el siguiente mes. La red neuronal se usa como alternativa mas flexible para capturar relaciones no lineales.
