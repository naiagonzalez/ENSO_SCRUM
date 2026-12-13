# MLSoft · Predicción de demanda eléctrica y generación renovable

Aplicación en Python con interfaz gráfica para crear, visualizar, guardar y reentrenar modelos de predicción de series temporales a partir de archivos CSV. Desarrollada por el Grupo H con Scrum para el escenario de Red Eléctrica de España (REE).

# Guía de instalación
Clona el repositorio:
git clone <https://github.com/naiagonzalez/ENSO_SCRUM.git>
cd <ENSO_SCRUM>

Crea y activa un entorno virtual:

python3 -m venv .venv
source .venv/bin/activate        # Linux, macOS y WSL
.venv\Scripts\activate           # Windows (PowerShell)

Instala las dependencias y ejecuta:


pip install -r requirements.txt
python src/main.py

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

`Prevista` y `Programada` se cargan, pero no se usan para entrenar el modelo: se quedan fuera de las variables de entrada. Ojo con lo contrario, porque cualquier otra columna numérica que tenga el archivo sí entraría en el modelo.

## Frecuencia temporal

Hay una fila cada 5 minutos y no falta ninguna, así que cada día tiene 288 filas. Las filas deberían ir en orden cronológico (si no lo están, la aplicación las ordena por `Hora`) y no puede haber dos con la misma hora.

La hora no tiene cambio de horario de verano. Los días en los que se cambia la hora, en marzo y en octubre, también tienen 288 filas, sin saltos ni horas repetidas.

La serie tiene que mantener siempre el mismo intervalo, porque las variables de retardo se calculan contando filas y no tiempo. `lag_1` es la fila anterior, es decir, 5 minutos antes. `lag_24` está 24 filas atrás, que son 2 horas y no 24 horas como podría hacer pensar el nombre.

## Valores inexistentes

Si una celda de `Real` está vacía o tiene texto que no es un número, se trata como valor inexistente (NaN). En el preprocesado, que de momento solo está en el modo consola (`ejecutar_flujo_consola` en `src/data_loader.py`), la aplicación avisa de cuántos hay y deja elegir qué hacer con ellos: eliminar esas filas, rellenarlas con la media o la mediana de una ventana temporal o rellenarlas con un valor constante.

Un 0, en cambio, no cuenta como valor inexistente. La aplicación lo toma como una medida válida.

## Tamaño mínimo

Al crear las variables de retardo se descartan las primeras 24 filas, así que el archivo necesita más de 24. Aparte, después de quitar esas 24 tiene que quedar suficiente para las ventanas de entrenamiento y de test que se elijan (tamaño de entrenamiento más tamaño de test).

## Datasets del proyecto

`Dataset_Prevision_Demanda.csv` va del 01/01/2025 a las 00:00 al 31/01/2026 a las 23:55. Tiene 114 048 filas, sin valores inexistentes, huecos ni horas duplicadas. La demanda real va de 1 769 a 44 036 MW, con una media de 29 306 MW.

`Dataset_Optimizacion_Demanda.csv` va del 01/01/2025 a las 00:00 al 30/11/2026 a las 23:55. Tiene 201 312 filas, también sin valores inexistentes, huecos ni horas duplicadas. La demanda real va de 1 769 a 45 772 MW, con una media de 30 165 MW.

El dataset de optimización incluye entero el de previsión (sus primeras 114 048 filas son idénticas) y le añade los meses de febrero a noviembre de 2026.

`Real` y `Prevista` cambian cada 5 minutos. `Programada` solo cambia cada 15 (en los minutos :00, :15, :30 y :45), así que en las filas intermedias se repite el mismo valor.

### Valores anómalos

Ninguno de los dos datasets tiene celdas vacías, pero sí hay valores que no corresponden a una demanda normal y que conviene tener en cuenta antes de entrenar.

El primero es el apagón peninsular del 28 de abril de 2025. Ese día, entre las 11:35 y las 19:50, `Real` está por debajo de 15 000 MW (son 100 filas y el mínimo es 1 769 MW). `Prevista` y `Programada` tardan más en recuperarse y siguen por debajo de 15 000 MW durante 427 y 426 filas, entre el 28 y el 29. No son errores de lectura, son datos reales, pero si no se tratan alteran el entrenamiento.

El segundo está en los días de cambio al horario de verano, el 30/03/2025 y el 29/03/2026: entre las 04:00 y las 04:55 (12 filas cada día) `Programada` vale 0. El caso de 2026 solo aparece en el dataset de optimización. Como el 0 no se considera valor inexistente, estas filas pasan el preprocesado sin que nadie las toque.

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