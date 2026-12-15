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
python src/main.py        # consola: crear modelos o cargar uno guardado
python -m src.gui         # interfaz gráfica
python -m src.gui_minima  # interfaz mínima de prueba (historia #3)
```

La interfaz hay que abrirla con `-m src.gui`. Si se lanza como `python src/gui.py` (o con el botón de ejecutar del editor) falla con `No module named 'src'`.

## Pruebas

```bash
pip install pytest
python -m pytest                      # todas las pruebas
python -m pytest -m "not integration" # sin las que usan los datasets reales (más rápido)
```

En Linux sin entorno gráfico las pruebas de la interfaz se saltan; con `xvfb-run -a python -m pytest` se ejecutan sobre una pantalla virtual.

El plan de pruebas funcionales está en `docs/plan_de_pruebas.md` y los resultados, en `docs/informe_pruebas.md`. Además, cada push o pull request a `main` que cambie el código lanza todas las pruebas en GitHub Actions (`.github/workflows/ci.yml`). Los resultados se ven en la pestaña Actions del repositorio, y desde ahí también se pueden lanzar a mano en Windows y macOS.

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

`Prevista` y `Programada` pueden estar en el archivo, pero por defecto los modelos no las usan: la purificación se queda solo con `Hora` y `Real`. En la interfaz se pueden elegir otras columnas de entrada y salida (pestaña Datos). El visualizador de demanda sí usa `Programada` para dibujar esa curva. Cualquier otra columna se ignora.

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
2. Purificación. Solo se usa la demanda `Real` (en la interfaz se puede elegir otra columna). Se quitan las fechas inválidas y repetidas, se ordena la serie, se rellenan los huecos de la rejilla de 5 minutos y se marcan los valores imposibles y atípicos. Después el usuario decide qué hacer con los valores inexistentes.
3. Separación. La serie se divide en dos ventanas temporales seguidas y sin solaparse: el test es el tramo final (por defecto, el último mes) y el entrenamiento, lo anterior. Nunca se separa al azar.
4. Creación de los modelos. Cada modelo se entrena solo con la ventana de entrenamiento.
5. Evaluación. Se recorre el test día a día y cada día se predice entero (288 valores) usando solo los datos anteriores a ese día. Así medimos el error que tendría el modelo prediciendo de verdad un día por delante. Se calculan MAE, RMSE y MAPE, en test y en entrenamiento.
6. Guardado. El mejor modelo se puede guardar en un archivo `.joblib` o `.pkl` junto con su descripción, el paso temporal, la variable observada, los hiperparámetros y las métricas.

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

# Optimización de hiperparámetros

Los hiperparámetros son los valores que se fijan antes de entrenar un modelo y que el entrenamiento no aprende por sí solo: la tasa de aprendizaje y el número de hojas del gradient boosting, la regularización (`alpha`) de Ridge o los días con los que se ajusta Holt-Winters. De ellos depende cuánto se adapta el modelo a los datos. Si se quedan cortos, el modelo no capta bien el ciclo de la demanda; si se pasan, se aprende de memoria el entrenamiento y falla con los días nuevos. Y lo que funcionaba con unos datos puede dejar de funcionar cuando llegan otros, por eso el optimizador se vuelve a lanzar con cada CSV actualizado.

## Métodos investigados

**Búsqueda en rejilla (Grid Search).** Se da una lista de valores para cada hiperparámetro y se prueban todas las combinaciones. Es fácil de entender y de repetir. El problema es que el número de combinaciones se multiplica con cada hiperparámetro que se añade, y solo encuentra valores que estén en la lista.

**Búsqueda aleatoria (Random Search).** En lugar de una lista, se da un rango para cada hiperparámetro y se sortea un número fijo de configuraciones. Con el mismo número de entrenamientos prueba más valores distintos de cada hiperparámetro, y el usuario decide cuánto tiempo le dedica. A cambio, puede no dar con la mejor combinación y, si no se fija la semilla, cada ejecución da un resultado distinto.

**Optimización bayesiana.** Usa los resultados de las configuraciones ya probadas para decidir cuál probar después, con un modelo que estima dónde es más probable que esté la mejor (lo hacen librerías como Optuna o scikit-optimize). Cuando cada entrenamiento es caro, suele necesitar muchos menos que las otras dos. Pero hay que instalar otra librería y, como cada configuración depende de las anteriores, no se pueden probar varias a la vez con la misma facilidad.

Implementamos las dos primeras. Nuestros modelos tienen dos o tres hiperparámetros cada uno, así que una rejilla pequeña se recorre entera en pocos minutos, y la búsqueda aleatoria sirve para probar valores que no están en la rejilla. La bayesiana compensaría con muchos más hiperparámetros o con entrenamientos mucho más lentos.

## Cómo funciona el optimizador

El código está en `src/optimizacion.py` y la pestaña de la interfaz, en `src/panel_optimizador.py`.

1. Se carga el CSV actualizado y se preprocesa con las mismas funciones y el mismo tratamiento de valores inexistentes que en la pestaña Datos.
2. Se separa en incrementos con ventanas temporales, nunca al azar. En cada incremento el entrenamiento empieza al principio de los datos y acaba un poco más tarde que en el anterior; justo después vienen la validación y el test, que tienen siempre el mismo tamaño. Por defecto, el entrenamiento empieza con 30 días y crece 90 días en cada incremento, y la validación y el test son de 7 días. Con `Dataset_Optimizacion_Demanda.csv` salen 8 incrementos. Si no hay datos ni para el primero, se explica el motivo y se cancela.
3. Cada configuración se entrena con el entrenamiento de cada incremento y se mide su error en la validación (validación cruzada con ventanas incrementales). Gana la que tiene menor error medio en validación.
4. La métrica general es la media del error en el test de todos los incrementos con la configuración ganadora. El test no se usa para elegir, solo para medir.
5. El modelo final se entrena con el entrenamiento y la validación del último incremento, que son los datos más recientes. Es el que se guarda.

Valores que prueba la rejilla:

| Modelo | Hiperparámetros | Configuraciones |
|---|---|---|
| Gradient boosting | `learning_rate`: 0,05 y 0,1 · `max_leaf_nodes`: 15 y 31 · `max_iter`: 200 y 400 | 8 |
| Ridge | `alpha`: 0,1, 1, 10 y 100 · `correccion_horas`: 0 y 6 | 8 |
| Holt-Winters | `dias_ajuste`: 14 y 28 · `tendencia`: ninguna o aditiva | 4 |
| Ingenuo estacional | `temporada`: 1 día y 7 días | 2 |

En la búsqueda aleatoria, el `learning_rate` sale de entre 0,02 y 0,2, las hojas de entre 10 y 63, las iteraciones de entre 100 y 500, `alpha` de entre 0,01 y 1000 y los días de ajuste de entre 7 y 42.

Resultados con `Dataset_Optimizacion_Demanda.csv` y las ventanas por defecto (MAPE medio en el test de los 8 incrementos, a un día vista):

- Gradient boosting: gana la configuración que ya usábamos (`learning_rate` 0,05, 31 hojas y 400 iteraciones), con un 2,81 %. Aquí la búsqueda sirve para confirmar que la elección era buena.
- Ridge: la búsqueda elige `alpha` = 100 y quita la corrección de las primeras horas, y el error baja del 3,39 % de la configuración de partida al 3,20 %.
- Holt-Winters: se queda con 14 días de ajuste en lugar de 28 (6,08 % de MAPE medio en validación frente a 6,59 %). Añadirle tendencia lo empeora mucho, hasta el 18-19 %.

Estos errores son más altos que el 1,89 % de noviembre de 2026 porque la media incluye semanas con más error, como la del 8 al 14 de mayo de 2025 (5,04 % con gradient boosting), y porque el primer incremento solo tiene 30 días de entrenamiento.

En el entorno donde lo probamos (Linux con dos núcleos), la rejilla tarda unos 11 segundos con Ridge, unos 2 minutos con gradient boosting y unos 7 con Holt-Winters, que es lento porque se vuelve a ajustar para cada día que predice.

# Interfaz gráfica

## Librerías gráficas investigadas

Antes de hacer la interfaz miramos varias librerías de Python para ventanas. Nos fijamos sobre todo en tres cosas: que fuera fácil de aprender en poco tiempo, que funcionara igual en Windows, macOS y Linux, y que se pudieran meter dentro las gráficas de matplotlib.

**Tkinter.** Viene con Python, así que no hay que instalar nada (salvo en el Python de Homebrew, donde hay que añadir `python-tk`). Tiene lo básico: ventanas, botones, cuadros de texto, desplegables, tablas y pestañas, y matplotlib trae una forma directa de meter una gráfica en una ventana (`FigureCanvasTkAgg`). Su punto débil es el aspecto, que por defecto parece de otra época; lo arreglamos con el tema `sv-ttk`, que además da el modo oscuro. Tampoco tiene componentes avanzados y la ventana no se puede tocar desde otro hilo, así que las tareas largas hay que pasarlas por una cola.

**PyQt / PySide.** Usan Qt, una librería muy completa con aspecto nativo, un diseñador visual de ventanas (Qt Designer) y muchos más componentes que Tkinter. A cambio, hay que instalarla aparte, pesa bastante más y cuesta más aprenderla. Además, PyQt tiene licencia GPL (PySide es LGPL), lo que importaría si el programa se quisiera distribuir.

**Kivy.** Está pensada para aplicaciones táctiles y móviles. Dibuja sus propios controles, así que no se parece a una aplicación de escritorio normal, y organiza las ventanas con su propio lenguaje (`.kv`). Para una herramienta de oficina con tablas y formularios no encaja.

**Dear PyGui.** Dibuja con la tarjeta gráfica y sus gráficas son muy rápidas incluso con muchos puntos. Pero funciona de una manera distinta a las demás (la ventana se redibuja entera en cada fotograma) y tiene menos documentación y ejemplos.

Elegimos Tkinter porque no añade dependencias, es la que más se usa para empezar y tiene todo lo que necesitamos para la aplicación, gráficas de matplotlib incluidas. Si el proyecto creciera mucho, PySide sería la alternativa.

## Interfaz mínima

Como primera prueba hicimos una ventana con un título, un cuadro de texto y un botón que, al pulsarlo, muestra en un mensaje lo que se ha escrito. Está en `src/gui_minima.py` y se abre con:

```bash
python -m src.gui_minima
```

# Manual de usuario

La aplicación se puede usar desde la consola o desde la interfaz gráfica. Las dos hacen los mismos cálculos, pero el visualizador de demanda solo está en la interfaz. Antes de empezar hay que seguir la guía de instalación y tener un CSV con el formato que se describe en "Formato esperado de los datos". Los dos datasets del campus virtual están en `data/raw` y sirven para probarlo todo.

## Desde la consola

`python src/main.py` abre un menú con tres opciones. Al terminar cualquiera de ellas se vuelve al menú, hasta que se elige la 3 (salir).

### Opción 1: crear y evaluar modelos

1. Escribe la ruta del CSV. Si el archivo no existe o no es válido, se explica el error y se vuelve a pedir; si dejas la ruta vacía, vuelves al menú. Cuando se lee bien, aparecen las primeras filas para comprobar que se ha leído correctamente.
2. Se muestra el informe de la purificación (fechas repetidas o inválidas, huecos, valores atípicos) y, si hay valores inexistentes, cuántos son. Eliges qué hacer con ellos: eliminar las filas, rellenarlos con la media o la mediana de una ventana (te pide cuántos pasos), con un valor constante (te pide el valor) o interpolarlos. Antes de aplicarlo pide confirmación (s/n). Si algo falla, explica el motivo y puedes elegir otra opción.
3. Separación en entrenamiento y test. Te pide el tamaño de las dos ventanas, como duración (`30D`, `12h`) o como número de pasos (`288`). Si dejas vacío el entrenamiento, se usa todo lo anterior al test. Si no hay datos suficientes, se cancela con un mensaje y puedes probar con otros tamaños.
4. Se crean y evalúan los cuatro modelos. Sale una tabla ordenada de mejor a peor con el MAE, el RMSE y el MAPE de cada uno, los hiperparámetros del mejor y un mensaje que dice si su error entra en el objetivo del cliente.
5. Por último te pregunta si quieres guardar el mejor modelo. Si dices que sí, escribe la ruta terminada en `.joblib` o `.pkl` (si la dejas vacía, se guarda en `models/modelo_demanda.joblib`). Después se vuelve a abrir el archivo para comprobar que se ha guardado bien.

### Opción 2: cargar un modelo guardado

Escribe la ruta de un archivo `.joblib` o `.pkl`. Si no existe, está corrupto o no es un modelo de esta aplicación, se explica el error y se vuelve a pedir otra ruta; con la ruta vacía se cancela. Si se carga bien, aparece "Modelo recuperado correctamente." seguido de la descripción del modelo, el paso temporal, la variable observada, el método con sus hiperparámetros y las métricas.

## Desde la interfaz gráfica

`python -m src.gui` abre una ventana con cinco pestañas que siguen el orden de uso. Las pestañas Modelos y Predicción están bloqueadas hasta que se termina el paso anterior, y la del optimizador, hasta que hay un modelo. Abajo hay una barra de estado que dice qué ha pasado en cada momento (en verde si ha ido bien y en rojo si hay un error), y arriba a la derecha el botón de modo oscuro.

### 1. Datos

Pulsa "Cargar CSV" y elige el archivo. Aparecen las primeras filas, el informe de la purificación y el número de valores inexistentes. Debajo de las primeras filas se eligen las columnas del modelo: la de entrada, con la fecha y la hora, y la de salida, que es la variable que se va a predecir. Por defecto son `Hora` y `Real`; si las cambias, los datos se vuelven a preparar y se descartan los modelos creados con las anteriores. Si hay alguno, elige el tratamiento en el desplegable (con la ventana o la constante si hacen falta) y pulsa "Aplicar preprocesado"; se pide confirmación y, al terminar, se avisa de que ha ido bien. Si no hay ninguno, los datos quedan listos directamente.

### 2. Modelos

Escribe el tamaño de la ventana de test (por defecto `30D`, el último mes) y, si quieres, el del entrenamiento. Elige la métrica con la que se ordenan los modelos y si se evalúan a un día o a una semana vista, y pulsa "Entrenar y comparar modelos". Mientras se entrenan, los botones se bloquean y se mueve una barra de progreso, pero la ventana no se queda congelada.

Al terminar aparece una tabla con los modelos, del mejor al peor. Si alguno no se ha podido crear (por ejemplo, porque hay pocos datos), se avisa del motivo y su fila sale marcada con "(error)". Pulsa una fila para elegir ese modelo: a la izquierda se ve su descripción, sus hiperparámetros, sus métricas y si cumple el objetivo del cliente. Con los botones de la derecha puedes guardarlo, cargar uno guardado o reentrenarlo con los datos que tengas cargados en ese momento (en ese caso se compara su error con el que tenía antes).

En el centro está la gráfica del modelo elegido en el periodo de test: la línea es lo que predijo y los puntos son la demanda observada en cada paso. Con el desplegable "Ver" eliges si mirar todo el test, la última semana o el último día, y con la barra de debajo puedes hacer zoom. Un modelo cargado desde un archivo no guarda su predicción del test, así que para ver su gráfica hay que reentrenarlo.

Debajo de las acciones hay tres botones que abren una ventana de información cada uno. "Descripción" enseña el modelo, la variable observada, el paso temporal y las fechas de entrenamiento y test; "Método e hiperparámetros", el método, la librería y el valor de cada hiperparámetro; y "Métrica general", el MAPE en test con el MAE, el RMSE y si entra en el objetivo del cliente.

### 3. Predicción

Elige el horizonte (12 horas, 1, 2 o 7 días) y pulsa "Predecir demanda". Se predice desde el final de los datos con el modelo elegido: a la izquierda salen los valores previstos hora a hora y a la derecha una gráfica con la demanda real de los dos últimos días y la prevista.

### 4. Visualizador de demanda

Sirve para comparar en una misma ventana temporal la demanda real, la programada por REE y la prevista por un modelo.

1. Pulsa "Cargar CSV (real y programada)". El CSV necesita las columnas `Hora` y `Real`, y también `Programada` para ver esa curva. Si falta, se carga igual y se avisa. Se propone como ventana la última semana del archivo.
2. Elige el modelo: el de la pestaña Modelos o uno guardado en un archivo.
3. Si quieres, cambia las fechas "Desde" y "Hasta" (formato `AAAA-MM-DD HH:MM`) y pulsa "Generar curva prevista". El modelo necesita datos anteriores a la ventana (hasta una semana, según el modelo); si no los hay, o las fechas no son válidas, se explica el motivo.

Hay cuatro gráficas: una por curva y otra con las tres juntas. Cada una tiene su propia granularidad en el eje temporal (5 minutos, 15 minutos, 1 hora o 1 día), que se cambia con los desplegables de encima. Con la barra de debajo se puede hacer zoom, moverse y guardar la imagen, y al pasar el ratón por una gráfica se leen los valores de las tres curvas en ese instante.

Debajo de las gráficas hay una tabla con la media, la máxima y la mínima de cada curva y a qué hora se dieron, y lo que se desvían la prevista y la programada de la real. Los tramos en los que falta algún dato salen sombreados en gris, y en el recuadro de datos se resume qué falta en la ventana.

### 5. Optimizador

Esta pestaña se activa sola en cuanto hay un modelo disponible, entrenado o cargado en la pestaña Modelos, y optimiza el modelo que esté elegido allí.

1. Revisa los tamaños de las ventanas: el entrenamiento inicial, la validación, el test y cuánto crece el entrenamiento en cada incremento. Se escriben como duración (`30D`, `12h`) o como número de pasos.
2. Elige el tipo de búsqueda (en rejilla o aleatoria; en la aleatoria, también cuántas configuraciones se sortean) y la métrica con la que se comparan.
3. Pulsa "Optimizar con un CSV actualizado" y elige el archivo. A partir de ahí todo va seguido: el CSV se carga, se preprocesa como en la pestaña Datos y se separa en incrementos. En cuanto está separado, aparecen el número de incrementos, una tabla con las filas de cada conjunto y el mensaje de confirmación. Luego empieza la optimización, con una barra que indica por qué configuración e incremento va. Si el archivo no es válido o no hay datos ni para el primer incremento, se explica el motivo y se cancela.
4. Al terminar, la tabla añade el error de cada incremento y abajo se resumen la mejor configuración y la métrica general. "Descripción", "Método e hiperparámetros optimizados" y "Métrica general" abren las mismas ventanas de información que en la pestaña Modelos, ahora con los datos de la optimización. "Guardar modelo optimizado" lo guarda en un `.joblib` o un `.pkl`, que después se abre en la pestaña Modelos con "Cargar modelo guardado".

La optimización usa el horizonte de evaluación ("Evaluar a") de la pestaña Modelos.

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