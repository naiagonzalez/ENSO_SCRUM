# Informe de pruebas

Historia #24, tareas #52 (ejecución de las pruebas manuales y registro de resultados) y #54 (informe final). Sigue el plan de `docs/plan_de_pruebas.md`; los identificadores CP-XX son los de ese plan.

Fecha de la última ronda: 15 de diciembre de 2026. Versión probada: `main` (7964c98) con las historias #5 y #24 añadidas.

## Resumen

- Pruebas automáticas: 286, todas correctas. Sin tkinter, como en un servidor sin entorno gráfico, pasan 226 y se saltan los 5 archivos de pruebas de la interfaz, que es lo esperado.
- Pruebas manuales: los 48 casos del plan dan el resultado esperado. Treinta y dos se han ejecutado sobre la aplicación con los datasets del campus; el resto, casos internos o de archivos rotos que no se pueden provocar con los datasets, se comprueban con su prueba automática.
- Defectos: se encontraron 5 en la aplicación y 1 en las propias pruebas. Todos están corregidos, tienen una prueba que los cubre y se ha repetido la ronda completa después.
- Pendiente antes de la release: repetir los casos manuales en macOS y Windows (apartado final) y comprobar que el workflow de GitHub Actions sale en verde después de subir los cambios.

## Entorno

| | |
|---|---|
| Sistema | Linux (kernel 6.18), con pantalla virtual (Xvfb) para la interfaz |
| Python | 3.12.3, con Tk 8.6 |
| Librerías | pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, statsmodels 0.15.0, matplotlib 3.11.2, joblib 1.6.0, pytest 9.2.0 |
| Datos | `Dataset_Prevision_Demanda.csv` (114 048 filas) y `Dataset_Optimizacion_Demanda.csv` (201 312 filas), de `data/raw` |

## Pruebas automáticas

Orden: `xvfb-run -a python -m pytest -v`. Duración: 67 segundos.

| Archivo de pruebas | Qué prueba | Pruebas | Resultado |
|---|---|---|---|
| `test_data_loader.py` | Carga de CSV (nuevo en esta historia) | 11 | Todas correctas |
| `test_purificacion.py` | Preprocesado y valores inexistentes | 44 | Todas correctas |
| `test_prediccion.py` | Separación, modelos, evaluación, predicción, guardar y cargar | 49 | Todas correctas |
| `test_feedback.py` | Mensajes sobre el objetivo del cliente | 19 | Todas correctas |
| `test_info_modelo.py` | Ventanas de información del modelo | 7 | Todas correctas |
| `test_grafica_modelo.py` | Gráfica del modelo | 7 | Todas correctas |
| `test_main.py` | Menú y flujos de la consola | 9 | Todas correctas |
| `test_gui.py` | Ventana principal | 15 | Todas correctas |
| `test_gui_minima.py` | Interfaz mínima | 3 | Todas correctas |
| `test_datos_demanda.py` | Datos del visualizador | 40 | Todas correctas |
| `test_visualizador.py` | Gráficas del visualizador | 21 | Todas correctas |
| `test_panel_visualizador.py` | Pestaña Visualizador | 11 | Todas correctas |
| `test_optimizacion.py` | Optimizador: separación incremental y búsqueda | 40 | Todas correctas |
| `test_panel_optimizador.py` | Pestaña Optimizador | 10 | Todas correctas |
| **Total** | | **286** | **286 correctas** |

Tres de ellas usan los datasets reales (marca `integration`) y son las más lentas: el optimizador con el dataset de optimización (11 s), el objetivo del cliente con gradient boosting (5 s) y el visualizador con el dataset de previsión.

Antes de esta historia había 212 pruebas. Las 74 nuevas cubren el optimizador (50), la carga de CSV (11) y los casos negativos que faltaban: predicciones con horizontes no válidos, letras donde va un número y la tabla y la gráfica de la pestaña Predicción.

## Pruebas manuales

Se abrió la aplicación con los dos datasets del campus y se siguieron los casos del plan en orden. Para cada uno se anotó lo que se vio.

| Caso | Resultado obtenido | Estado |
|---|---|---|
| CP-01 | `Dataset_Prevision_Demanda.csv` se carga al momento: 114 048 filas, 5 primeras filas, columnas `Hora` y `Real`, y el aviso de 119 valores inexistentes | Correcto |
| CP-02 | Comprobado con su prueba automática (separadores `;`, tabulador y `\|`) | Correcto |
| CP-03 | En la consola, `data/raw/no_existe.csv` da "[Error] No se encontró el archivo CSV" y se vuelve a pedir la ruta; vacía, se vuelve al menú | Correcto |
| CP-04, CP-05 | Comprobados con sus pruebas automáticas | Correcto |
| CP-06 | Comprobado con su prueba automática | Correcto |
| CP-07 | `Dataset_Optimizacion_Demanda.csv`: 201 312 filas leídas en 0,11 s y purificadas en 0,23 s en total | Correcto |
| CP-08 | Se detectan solos los 119 valores inexistentes del dataset, sin que el usuario haga nada | Correcto |
| CP-09 a CP-11 | Comprobados con sus pruebas automáticas | Correcto |
| CP-12 | Al responder que no: "Preprocesado cancelado. Puedes cambiar las opciones y volver a aplicarlo.". Al responder que sí: "Preprocesado aplicado correctamente (interpolar)." | Correcto |
| CP-13 | Con "abc" en la constante: "El valor constante tiene que ser un número y has escrito 'abc'." | Correcto (tras corregir D-01) |
| CP-14 | Comprobado con su prueba automática | Correcto |
| CP-15 | Con test de `30D`: entrenamiento de 105 408 filas (01/01/2025 - 01/01/2026) y test de 8 640 (02/01/2026 - 31/01/2026), en la ventana de "Modelos creados" | Correcto (tras corregir D-03) |
| CP-16 | Con `900D`: "No hay datos suficientes para esta separación: hacen falta 259201 valores y la serie tiene 114048." y se cancela | Correcto |
| CP-17 | Con `abc`: "'abc' no es un tamaño válido. Usa, por ejemplo, 30D, 12h o 288." | Correcto |
| CP-18 | Cuatro modelos en 20 s. Orden por MAPE en test: gradient boosting 3,35 %, Ridge 4,42 %, ingenuo 5,27 %, Holt-Winters 7,68 % | Correcto |
| CP-19 | Comprobado con su prueba automática | Correcto |
| CP-20 | Gráfica con una línea (predicción) y una serie de puntos (observado); el selector "Ver" cambia el tramo | Correcto |
| CP-21 | Se abren las tres ventanas: "Descripción del modelo", "Método e hiperparámetros" y "Métrica general del modelo" | Correcto |
| CP-22, CP-23 | Comprobados con sus pruebas automáticas | Correcto |
| CP-24 | Comprobado con su prueba de integración (gradient boosting por debajo del 2 % en noviembre de 2026) | Correcto |
| CP-25 | Horizonte de 1 día: 288 valores previstos (24 filas en la tabla, una por hora) del 01/02/2026 00:00 al 23:55 y la gráfica con la real y la prevista | Correcto |
| CP-26 | Con el modelo cargado de un `.pkl`, la predicción a 12 h sale bien (144 valores) | Correcto |
| CP-27 | Con `abc`: "'abc' no es un tamaño válido...". Con `0`: "El número de pasos a predecir tiene que ser un entero mayor que 0." | Correcto (tras corregir D-04) |
| CP-28 | Comprobado con sus pruebas automáticas | Correcto |
| CP-29 | Se guarda en `.pkl`, se vuelve a cargar con "Modelo recuperado correctamente." y la descripción ya no repite la variable ni el paso | Correcto (tras corregir D-02) |
| CP-30 | Un archivo de texto con extensión `.joblib`: "Archivo corrupto o con un formato no reconocido: corrupto.joblib", y se puede elegir otro | Correcto |
| CP-31 | En el visualizador se propone la ventana del 25/01/2026 00:00 al 31/01/2026 23:55 y se avisa de 12 pasos sin dato en la programada | Correcto |
| CP-32 | Curva prevista de 2 016 valores, del 25/01/2026 00:00 al 31/01/2026 23:55, en las cuatro gráficas | Correcto |
| CP-33 | Cambiar la gráfica superpuesta a "1 día" solo cambia esa gráfica | Correcto |
| CP-34 | Tabla con la media, la máxima y la mínima de cada curva (real: media 32 752 MW, máxima 41 389 MW el 28/01 a las 13:30) | Correcto |
| CP-35 | Sin CSV: "Primero carga el CSV con la demanda real y la programada.". Con la fecha `2026-13-45`: "La fecha 'Desde' (2026-13-45) no es válida. Usa el formato AAAA-MM-DD HH:MM." | Correcto |
| CP-36 | Los 12 pasos sin dato de la programada salen sombreados y en el aviso | Correcto |
| CP-37 | Sin modelo, la pestaña Optimizador está deshabilitada; al elegir el Ridge, se habilita | Correcto |
| CP-38 | Con el Ridge y las ventanas por defecto: 201 312 filas preprocesadas, 8 incrementos (de 8 640 a 190 080 filas de entrenamiento, 2 016 de validación y de test), confirmación y, en 10 s, mejor configuración `alpha=100.0, correccion_horas=0.0` con un MAPE medio en test del 3,20 % | Correcto |
| CP-39 | Se guarda el modelo optimizado en `.joblib`; al cargarlo en la pestaña Modelos, la métrica general dice "MAPE medio en el test de los 8 incrementos [...]: 3,20 %" | Correcto |
| CP-40 | Comprobado con su prueba de integración; además, con gradient boosting (2,81 %) y Holt-Winters (6,16 %) | Correcto |
| CP-41 | Con un entrenamiento inicial de `900D`: "No hay datos suficientes para hacer ni la separación inicial [...]" y se cancela | Correcto (tras corregir D-05) |
| CP-42 | Con un archivo que no es CSV: "Formato de archivo inválido: se esperaba un archivo con extensión .csv." y se cancela | Correcto |
| CP-43, CP-44 | Comprobados con sus pruebas automáticas | Correcto |
| CP-45 | La interfaz mínima se abre con el título "ENSO_SCRUM · Interfaz mínima"; al escribir "Hola, REE" y pulsar el botón sale "Has escrito: Hola, REE" | Correcto |
| CP-46 | En la consola: opción 1 con el dataset de previsión (interpolar, test de 30 días, guardar el modelo), opción 2 para cargarlo y opción 3 para salir. Tarda 22 s | Correcto |
| CP-47 | La opción 7 del menú da "[Error] Opción no válida. Elige 1, 2 o 3." | Correcto |
| CP-48 | El modo oscuro cambia la ventana, las tablas y las gráficas; el botón pasa a "Modo claro" | Correcto |

## Defectos encontrados y corregidos

| ID | Dónde | Qué pasaba | Corrección | Prueba que lo cubre |
|---|---|---|---|---|
| D-01 | Preprocesado (interfaz y consola) | Al escribir letras en la constante o en la ventana, el error salía en inglés ("could not convert string to float") | Función `leer_numero` en `purificacion.py`, que da un mensaje en español y acepta la coma decimal | `test_gui.py::test_preprocesado_con_letras_en_la_constante`, `test_purificacion.py::TestLeerNumero`, `test_menu_consola_con_letras_en_la_constante` |
| D-02 | Cargar modelo (interfaz y consola) | La descripción repetía la variable observada y el paso temporal, que salen justo debajo | `_descripcion_breve` en `prediccion.py`, usada también por las ventanas de información | `test_prediccion.py::test_guardar_y_cargar` (la variable aparece una vez) |
| D-03 | Pestaña Modelos | Las filas de entrenamiento y test solo se veían en la barra de estado, que se sobrescribe enseguida | La ventana "Modelos creados" también dice las filas y las fechas de cada conjunto | `test_gui.py::test_tras_entrenar_se_ve_la_grafica_y_la_informacion` |
| D-04 | `pronosticar` | Un horizonte que no era una duración daba el error de pandas, en inglés | Mensaje en español con ejemplos | `test_prediccion.py::test_pronosticar_con_horizonte_no_valido` |
| D-05 | Pestaña Optimizador | Con datos insuficientes, el mensaje decía dos veces "Se cancela el proceso." | La frase solo la añade la ventana | `test_panel_optimizador.py::test_csv_sin_datos_suficientes_cancela` |
| D-06 | Pruebas de la interfaz | Al pasar las pruebas salían avisos de tkinter, porque Python liberaba ventanas de pruebas anteriores desde el hilo de la optimización | Las ventanas de prueba se liberan al cerrarse (`gc.collect()` en `conftest.py`) | Toda la batería se ejecuta sin avisos |

D-01, D-02 y D-03 salieron al revisar el código contra los requisitos; D-04 y D-05, al preparar y ejecutar los casos negativos del plan; D-06, al pasar las pruebas nuevas.

## Ronda final

Después de las correcciones se repitieron las 286 pruebas automáticas (todas correctas, sin avisos) y los casos manuales afectados por los defectos (CP-13, CP-15, CP-27, CP-29 y CP-41), que ahora dan el resultado esperado.

## Integración continua

El workflow `.github/workflows/ci.yml` se lanza con cada push o pull request a `main` que cambie `src/`, `tests/`, las dependencias o el propio workflow. Instala el proyecto en Ubuntu, pasa todas las pruebas con una pantalla virtual y ejecuta la consola de principio a fin con el dataset de previsión (crear los modelos, guardar el mejor y volver a cargarlo). El informe de pytest y la salida de la consola quedan guardados en la ejecución. Desde la pestaña Actions ("Run workflow") se pueden pasar las mismas pruebas en Windows y macOS.

El paso de la consola se ha probado en local con las mismas respuestas que usa el workflow. El workflow en sí todavía no se ha ejecutado en GitHub: hay que comprobarlo después de subir los cambios.

## Repetición en otros sistemas

Antes de la release hay que repetir los casos manuales en los ordenadores del equipo. Cuando se haga, se apunta aquí.

| Sistema | Fecha | Quién | Resultado |
|---|---|---|---|
| macOS | | | |
| Windows | | | |
| GitHub Actions (Ubuntu) | | | |
| GitHub Actions (Windows y macOS, a mano) | | | |
