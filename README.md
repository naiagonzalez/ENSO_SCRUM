# MLSoft · Predicción de demanda eléctrica y generación renovable

Aplicación en Python con interfaz gráfica para crear, visualizar, guardar y reentrenar modelos de predicción de series temporales a partir de archivos CSV. Desarrollada por el Grupo H con Scrum para el escenario de Red Eléctrica de España (REE).

# Guía de instalación

Clona el repositorio y entra en la carpeta:

```bash
git clone https://github.com/naiagonzalez/ENSO_SCRUM.git
cd ENSO_SCRUM
```

Crea y activa un entorno virtual. En macOS con Python de Homebrew es obligatorio, porque Homebrew no deja instalar librerías directamente en su Python:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux, macOS y WSL
.venv\Scripts\activate           # Windows (PowerShell)
```

Instala las dependencias:

```bash
pip install -r requirements.txt
```

La interfaz gráfica usa tkinter, que viene con Python salvo en Homebrew. Si al abrirla sale `No module named '_tkinter'`, instálalo con `brew install python-tk@3.XX`, cambiando `3.XX` por tu versión de Python (por ejemplo, `python-tk@3.15`).

## Cómo se ejecuta

Desde la carpeta `ENSO_SCRUM`, con el entorno virtual activado:

```bash
python src/main.py      # consola: crear modelos o cargar uno guardado
python -m src.gui       # interfaz gráfica
```

La interfaz hay que abrirla con `-m src.gui`. Si se lanza como `python src/gui.py` (o con el botón de ejecutar del editor) falla con `No module named 'src'`.

## Pruebas

```bash
pip install pytest
python -m pytest                      # todas las pruebas
python -m pytest -m "not integration" # sin las que usan los datasets reales (más rápido)
```

# Formato esperado de los datos

La aplicación trabaja con series temporales de demanda eléctrica guardadas en archivos CSV. En este apartado explicamos cómo tiene que ser un archivo para que la aplicación lo cargue y lo procese bien, tomando como referencia los dos datasets del proyecto (`data/raw/`).

## Archivo

El archivo tiene que tener extensión `.csv`; con cualquier otra extensión se rechaza. La primera fila es obligatoriamente la cabecera, con los nombres de las columnas, y debajo tiene que haber al menos una fila de datos (un archivo vacío o con solo la cabecera no vale).

Nuestros datasets usan la coma como separador, pero también valen el punto y coma, el tabulador y la barra vertical, porque el separador se detecta solo. La codificación esperada es UTF-8 y, si falla, se prueba con Latin-1.

## Columnas

Así empieza cualquiera de los dos datasets:

```
Hora,Real,Prevista,Programada
2025-01-01 00:00,24620,25052,24805
2025-01-01 00:05,24701,24943,24805
```

- `Hora` (obligatoria): fecha y hora de la medida, con el formato `AAAA-MM-DD HH:MM`. Es el índice temporal de la serie.
- `Real` (obligatoria): demanda eléctrica real medida, en números enteros. Es lo que predice el modelo.
- `Prevista` (opcional): demanda prevista por REE para ese momento, en números enteros.
- `Programada` (opcional): demanda programada por REE para ese momento, en números enteros.

Los valores de demanda están en MW, que son las unidades en las que publica REE (el CSV no lo indica en ningún sitio). Los nombres de las columnas tienen que escribirse exactamente así, `Hora` y `Real`, respetando las mayúsculas.

`Prevista` y `Programada` pueden estar en el archivo, pero los modelos no las usan: la purificación se queda solo con `Hora` y `Real`. Cualquier otra columna también se ignora.

## Frecuencia temporal

Hay una fila cada 5 minutos y no falta ninguna, así que cada día tiene 288 filas. Las filas deberían ir en orden cronológico (si no lo están, la aplicación las ordena por `Hora`) y no puede haber dos con la misma hora.

La hora no tiene cambio de horario de verano. Los días en los que se cambia la hora, en marzo y en octubre, también tienen 288 filas, sin saltos ni horas repetidas.

Si faltan filas, la purificación coloca la serie sobre una rejilla regular de 5 minutos y los huecos pasan a ser valores inexistentes. Los modelos buscan la demanda de días anteriores por fecha y no por número de fila, así que un hueco no desplaza el resto de los datos.

## Valores inexistentes

Cuentan como valores inexistentes las celdas de `Real` vacías o con texto que no es un número, los huecos de la serie, los valores menores o iguales que 0 (una demanda de 0 MW no es una medida real) y los valores atípicos que detecta la purificación (ver "Valores anómalos").

La aplicación avisa de cuántos hay y deja elegir qué hacer con ellos: eliminar esas filas, rellenarlas con la media o la mediana de una ventana temporal (el usuario elige el tamaño), rellenarlas con un valor constante o interpolarlas en el tiempo. En la consola se elige con un menú y en la interfaz con el botón "Aplicar preprocesado"; en los dos casos se pide confirmación antes de aplicar el cambio y se muestra un mensaje al terminar.

## Tamaño mínimo

El modelo de regresión usa la demanda de 1, 2 y 7 días antes, así que la ventana de entrenamiento tiene que tener bastante más de 7 días de datos. Además, el archivo tiene que dar para las dos ventanas que se elijan (entrenamiento más test). Si no da, la separación se cancela con un mensaje que lo explica.

## Datasets del proyecto

`Dataset_Prevision_Demanda.csv` va del 01/01/2025 a las 00:00 al 31/01/2026 a las 23:55. Tiene 114 048 filas, sin valores inexistentes, huecos ni horas duplicadas. La demanda real va de 1 769 a 44 036 MW, con una media de 29 306 MW.

`Dataset_Optimizacion_Demanda.csv` va del 01/01/2025 a las 00:00 al 30/11/2026 a las 23:55. Tiene 201 312 filas, también sin valores inexistentes, huecos ni horas duplicadas. La demanda real va de 1 769 a 45 772 MW, con una media de 30 165 MW.

El dataset de optimización incluye entero el de previsión (sus primeras 114 048 filas son idénticas) y le añade los meses de febrero a noviembre de 2026.

`Real` y `Prevista` cambian cada 5 minutos. `Programada` solo cambia cada 15 (en los minutos :00, :15, :30 y :45), así que en las filas intermedias se repite el mismo valor.

### Valores anómalos

Ninguno de los dos datasets tiene celdas vacías, pero sí hay valores que no corresponden a una demanda normal y que conviene tener en cuenta antes de entrenar.

El primero es el apagón peninsular del 28 de abril de 2025. Ese día, entre las 11:35 y las 19:50, `Real` está por debajo de 15 000 MW (son 100 filas y el mínimo es 1 769 MW). `Prevista` y `Programada` tardan más en recuperarse y siguen por debajo de 15 000 MW durante 427 y 426 filas, entre el 28 y el 29. No son errores de lectura, son datos reales, pero si no se tratan alteran el entrenamiento.

La purificación lo detecta comparando cada valor con la misma hora de los tres días anteriores y posteriores. Si se aleja más de un 40 %, lo marca como atípico y lo trata como valor inexistente. Con ese umbral, en nuestros datos solo salta el apagón (119 valores); los festivos y los fines de semana no.

El segundo está en los días de cambio al horario de verano, el 30/03/2025 y el 29/03/2026: entre las 04:00 y las 04:55 (12 filas cada día) `Programada` vale 0. El caso de 2026 solo aparece en el dataset de optimización. No afecta a los modelos, porque solo usan `Real`.

# Subsistema de previsión de demanda

Esta parte del programa está en `src/purificacion.py` y `src/prediccion.py`. La consola (`src/main.py`) y la interfaz (`src/gui.py`) siguen los mismos pasos.

## Pasos

1. Carga. Se lee el CSV y se muestran las primeras filas para comprobar que se ha leído bien.
2. Purificación. Solo se usa la demanda `Real`. Se quitan las fechas inválidas y repetidas, se ordena la serie, se rellenan los huecos de la rejilla de 5 minutos y se marcan los valores imposibles y atípicos. Después el usuario decide qué hacer con los valores inexistentes.
3. Separación. La serie se divide en dos ventanas temporales seguidas y sin solaparse: el test es el tramo final (por defecto, el último mes) y el entrenamiento, lo anterior. Nunca se separa al azar.
4. Creación de los modelos. Cada modelo se entrena solo con la ventana de entrenamiento.
5. Evaluación. Se recorre el test día a día y cada día se predice entero (288 valores) usando solo los datos anteriores a ese día. Así medimos el error que tendría el modelo prediciendo de verdad un día por delante. Se calculan MAE, RMSE y MAPE, en test y en entrenamiento.
6. Guardado. El mejor modelo se puede guardar en un archivo `.joblib` junto con su descripción, el paso temporal, la variable observada, los hiperparámetros y las métricas.

## Modelos

- Regresión con gradient boosting (scikit-learn, `HistGradientBoostingRegressor`). Usa la hora del día, el día de la semana, si es festivo nacional, la época del año y la demanda a la misma hora 1, 2 y 7 días antes. Predice un día entero de una vez y, para horizontes más largos, encadena días. Al empezar a predecir corrige las primeras horas con el error que estaba cometiendo en la última hora conocida (esa corrección pierde peso con las horas; el valor de 6 horas se eligió con octubre de 2026 como mes de validación).
- Regresión lineal Ridge (scikit-learn). Las mismas variables, con un modelo lineal.
- Suavizado exponencial triple, Holt-Winters (statsmodels), con estacionalidad diaria y ajustado con los últimos 28 días.
- Ingenuo estacional: repite lo que pasó a la misma hora de la semana anterior. Sirve de referencia: un modelo que no lo mejora no aporta nada.

Resultados con `Dataset_Optimizacion_Demanda.csv`, entrenando hasta octubre de 2026 y evaluando en noviembre de 2026 (MAPE a un día vista): gradient boosting 1,89 %, Ridge 3,75 %, ingenuo 4,15 % y Holt-Winters 7,75 %. El gradient boosting entra en el objetivo del cliente (1,5 %-2 %). A una semana vista sube a un 2,5 %, aproximadamente. Con `Dataset_Prevision_Demanda.csv` el test cae en enero de 2026, justo después de Navidad y con el festivo de Reyes, y el error sube al 3,35 %.

El MAPE de entrenamiento de Holt-Winters (0,46 %) es mucho menor que el de test porque statsmodels lo calcula prediciendo cada valor con el anterior ya conocido, lo que es mucho más fácil que predecir un día entero.

## Librerías investigadas

**pandas.** La usamos para leer el CSV y para todo el trabajo con fechas: ordenar, quitar duplicados, rellenar huecos, ventanas móviles e interpolación. A su favor tiene que lee CSV grandes rápido (los 201 312 registros del dataset de optimización tardan menos de un segundo) y que con muy poco código se manejan series temporales. En contra, carga todo en memoria y su comportamiento cambia algo entre versiones, así que conviene fijar una versión mínima.

**scikit-learn.** De aquí salen la regresión Ridge y el gradient boosting. Todos sus modelos se usan igual (`fit` y `predict`), está muy bien documentada, es rápida y deja consultar los hiperparámetros con `get_params()`, que es lo que mostramos al cargar un modelo. La desventaja es que no está pensada para series temporales, así que las variables de calendario, los retardos y la evaluación por días hemos tenido que construirlos a mano.

**statsmodels.** De aquí sale Holt-Winters. Trae los métodos clásicos de series temporales (los suavizados SES, DES y TES, ARIMA y SARIMA) y ajusta sus parámetros sola. Pero es más lenta, da avisos de convergencia con series largas y, con datos cada 5 minutos, la estacionalidad diaria es de 288 pasos y la semanal no se puede modelar a la vez. Por eso Holt-Winters queda muy por detrás. ARIMA no lo incluimos porque un SARIMA con un periodo estacional de 288 pasos es muy costoso de ajustar.

**numpy** la usan las tres anteriores por debajo y nosotros solo para cálculos sueltos (senos y cosenos de la hora y métricas). **joblib** sirve para guardar y cargar los modelos.


# Guardar y cargar modelos

Un modelo entrenado se puede guardar en un archivo y recuperar más tarde sin volver a entrenarlo, desde la interfaz (pestaña Modelos) o desde la consola (opción 2 del menú). Al cargarlo se confirma que se ha recuperado bien y se muestran su descripción, el paso temporal, la variable observada, el método con sus hiperparámetros y las métricas. Si el archivo no existe, está corrupto o no contiene un modelo de esta aplicación, se explica el motivo y se puede elegir otro.

El archivo guarda el modelo junto con esa información. El formato lo decide la extensión: `.joblib` usa joblib y `.pkl` usa pickle. Si no se pone ninguna, se guarda como `.joblib`.

## pickle y joblib

Investigamos los dos métodos. pickle es el módulo de la biblioteca estándar de Python que convierte cualquier objeto en bytes (lo serializa) para reconstruirlo después. No hay que instalar nada y sirve para casi cualquier objeto. joblib hace lo mismo, pero está pensado para objetos con arrays de numpy grandes, como muchos modelos de scikit-learn: los guarda de forma más eficiente y permite comprimirlos.

Con nuestro mejor modelo (gradient boosting) los dos se comportan casi igual: el archivo ocupa unos 1,4 MB en ambos casos, y guardar o cargar tarda menos de 30 ms. Con compresión (`compress=3`), joblib lo deja en 631 KB, aunque tarda unas cuatro veces más en guardar. La diferencia se notaría con modelos más grandes, así que usamos joblib por defecto y dejamos pickle como alternativa.

Los dos tienen los mismos límites. Al cargar un archivo se ejecuta código, de modo que solo hay que abrir modelos de confianza. Además, un modelo guardado con una versión de scikit-learn puede no cargar bien con otra muy distinta; para saberlo, el archivo apunta las versiones con las que se creó.

# Manual de usuario

Pendiente de redactar cuando la aplicación esté terminada.

# Autoría y derechos de utilización 

Este proyecto ha sido desarrollado por el equipo de desarrollo en el marco de la práctica de 
Ingeniería de Software — Desarrollo ágil con Scrum formado por:

- # Martín Morrogh-Bernard Pillado
- # Brenda de la Caridad Meneses Domínguez
- # Naia González Rodríguez
- # Iván Wenjie García Gómez

Los datos de referencia y contexto del dominio corresponden al escenario de predicción de demanda eléctrica y generación de energía renovable para **Red Eléctrica de España (REE)**.

# Derechos de utilización
El código fuente, los scripts, los modelos y la documentación incluidos en este repositorio se utilizan con fines exclusivamente académicos y docentes dentro de la asignatura, salvo acuerdo expreso en contrario del equipo y del profesor/Product Owner. Los datos externos o conjuntos de datos empleados conservan las condiciones de uso o licencias de su fuente de origen. 