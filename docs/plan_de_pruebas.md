# Plan de pruebas funcionales

Historia #24, tareas #49 (plan de pruebas) y #50 (pruebas automáticas con pytest).

Este plan sirve para comprobar, antes de publicar la release, que todo lo que hemos implementado en las historias #1 a #5 funciona y que, cuando algo va mal, el usuario recibe un mensaje claro. Cada caso dice qué hace el usuario, qué tiene que pasar y qué prueba automática lo cubre. Los resultados de cada ejecución se apuntan en `docs/informe_pruebas.md`.

## Entorno

- Python 3.10 o superior, con las dependencias de `requirements.txt` y `pytest`.
- Datos: los dos datasets del campus virtual, en `data/raw` (`Dataset_Prevision_Demanda.csv`, unos 13 meses cada 5 minutos, y `Dataset_Optimizacion_Demanda.csv`, unos 23 meses). Las pruebas automáticas, además, crean sus propios CSV pequeños con una demanda sintética.
- Sistemas: Linux (GitHub Actions, en cada push o pull request), macOS (los ordenadores del equipo) y Windows (a mano desde GitHub Actions).

## Cómo se ejecutan

Pruebas automáticas, desde la carpeta del proyecto y con el entorno virtual activado:

```bash
python -m pytest                       # todas
python -m pytest -m "not integration"  # sin las que usan los datasets reales
python -m pytest tests/test_gui.py -v  # un archivo concreto, viendo cada prueba
```

Las pruebas de la interfaz abren ventanas de verdad. Si no hay pantalla (por ejemplo, en un servidor Linux), se saltan; con `xvfb-run -a python -m pytest` se ejecutan sobre una pantalla virtual, que es lo que hace GitHub Actions.

Pruebas manuales: se abre la aplicación con `python -m src.gui` (y la consola con `python src/main.py`) y se siguen los casos en el orden de las tablas, con los datasets del campus. Lo que pase en cada uno se anota en el informe, y si algo falla se apunta como defecto, se corrige y se repite el caso.

## Funcionalidades clave

| Código | Funcionalidad | Historia | Dónde está |
|---|---|---|---|
| F1 | Carga de datos (CSV) | #1 | `data_loader.py`, pestaña Datos, consola |
| F2 | Preprocesado (valores inexistentes) | #1 | `purificacion.py`, pestaña Datos, consola |
| F3 | Separación en entrenamiento y test | #1 | `prediccion.py`, pestaña Modelos, consola |
| F4 | Creación de los modelos, gráfica y métricas | #1 y #3 | `prediccion.py`, `grafica_modelo.py`, `info_modelo.py`, pestaña Modelos |
| F5 | Predicciones con un modelo creado o cargado | #1 y #3 | `prediccion.py`, pestaña Predicción |
| F6 | Guardar y cargar modelos | #2 | `prediccion.py`, pestaña Modelos, consola |
| F7 | Visualizador de demanda | #4 | `datos_demanda.py`, `visualizador.py`, pestaña Visualizador |
| F8 | Optimizador de modelos | #5 | `optimizacion.py`, `panel_optimizador.py`, pestaña Optimizador |
| F9 | Otras: interfaz mínima, menú de consola, modo oscuro | #3 | `gui_minima.py`, `main.py`, `gui.py` |

## Casos de prueba

En la columna "Tipo", (+) es un escenario positivo (el usuario hace lo que se espera) y (−) uno negativo (un error del usuario o de los datos). La columna "Prueba automática" da el archivo de `tests/` y el nombre de la prueba; "solo manual" quiere decir que ese caso se comprueba a mano. Los casos marcados con ★ son los más complicados y se explican después de las tablas.

### F1 · Carga de datos

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-01 | (+) | En la pestaña Datos, pulsa "Cargar CSV" y elige `Dataset_Prevision_Demanda.csv` | Se ven las 5 primeras filas, el número de filas, el informe de la purificación y las columnas `Hora` y `Real` elegidas por defecto | `test_gui.py::test_al_cargar_se_proponen_hora_y_real`, `test_data_loader.py::test_carga_un_csv_valido` |
| CP-02 | (+) | Carga un CSV separado por `;`, tabuladores o `\|` | Se lee igual que uno separado por comas | `test_data_loader.py::test_detecta_otros_separadores` |
| CP-03 | (−) | En la consola, escribe la ruta de un archivo que no existe | Sale "No se encontró el archivo CSV" y vuelve a pedir la ruta | `test_main.py::test_reintenta_si_el_csv_no_existe`, `test_data_loader.py::test_archivo_que_no_existe` |
| CP-04 | (−) | Elige un archivo que no es `.csv` | Error que pide un archivo con extensión `.csv` | `test_data_loader.py::test_extension_no_valida` |
| CP-05 | (−) | Elige un CSV vacío o que solo tiene la cabecera | Error "Archivo corrupto", sin cerrarse la aplicación | `test_data_loader.py::test_archivo_vacio`, `test_solo_con_espacios`, `test_solo_la_cabecera` |
| CP-06 | (−) | Elige un CSV sin ninguna columna de fechas | Error "Error al cargar el CSV" que explica que no hay columna con fechas | `test_gui.py::test_csv_sin_columna_de_fechas` |
| CP-07 | (+) | Carga `Dataset_Optimizacion_Demanda.csv` (201 312 filas) | Se carga en uno o dos segundos y la ventana sigue respondiendo | `test_prediccion.py::TestConDatosReales`, `test_optimizacion.py::test_optimizacion_con_el_dataset_del_campus` (integración) |

### F2 · Preprocesado

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-08 | (+) | Carga un CSV con huecos, ceros o caídas como la del apagón | Se detectan solos y se dice cuántos valores inexistentes hay (119 en los datasets del campus) | `test_purificacion.py::test_rellena_huecos_de_la_serie`, `test_ceros_y_negativos_son_inexistentes`, `test_detecta_una_caida_como_la_del_apagon` |
| CP-09 | (+) | Elige "eliminar" y aplica | Se quitan las filas sin valor | `test_purificacion.py::TestTratarInexistentes::test_eliminar`, `TestMenuConsola::test_elimina_tras_confirmar` |
| CP-10 | (+) | Elige "media" o "mediana" con una ventana de 12 pasos | Cada hueco se rellena con la media o la mediana de su ventana | `test_purificacion.py::test_media_de_ventana`, `test_mediana_de_ventana` |
| CP-11 | (+) | Elige "constante" y escribe un número (también con coma decimal) | Los huecos se rellenan con ese número | `test_purificacion.py::test_constante`, `TestLeerNumero::test_numeros_validos` |
| CP-12 | (+) | Pulsa "Aplicar preprocesado" y responde que no; después, que sí | Si dice que no, no cambia nada; si dice que sí, aparece "Preprocesado completado" | `test_purificacion.py::TestMenuConsola::test_cancelar_y_elegir_otra_opcion` (consola); en la interfaz, solo manual |
| CP-13 | (−) | Elige "constante" y escribe letras | "El valor constante tiene que ser un número y has escrito 'abc'." | `test_gui.py::test_preprocesado_con_letras_en_la_constante`, `test_purificacion.py::test_menu_consola_con_letras_en_la_constante`, `TestLeerNumero::test_error_claro` |
| CP-14 | (−) | Escribe una ventana de 0 pasos o un método que no existe | Error que explica qué valores se admiten | `test_purificacion.py::test_ventana_no_valida`, `test_metodo_desconocido`, `TestMenuConsola::test_opcion_no_valida` |

### F3 · Separación en entrenamiento y test

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-15 | (+) | Deja el test en `30D` y entrena | Dos ventanas seguidas, sin solaparse; se dicen las filas y las fechas de cada una | `test_prediccion.py::TestSeparacion::test_ventanas_ordenadas_y_disjuntas`, `test_tamano_de_entrenamiento`, `test_gui.py::test_tras_entrenar_se_ve_la_grafica_y_la_informacion` |
| CP-16 | (−) | Pide un test más largo que los datos (`900D`) | "No hay datos suficientes para esta separación" y se cancela | `test_prediccion.py::test_datos_insuficientes`, `test_main.py::test_separacion_imposible_y_reintento` |
| CP-17 | (−) | Escribe un tamaño que no es una duración (`abc`) | Error con ejemplos de tamaños válidos | `test_prediccion.py::test_tamano_no_valido`, `TestConsola::test_separar_tamano_no_valido` |

### F4 · Creación de los modelos, gráfica y métricas

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-18 | (+) | Pulsa "Entrenar y comparar modelos" | Mensaje de éxito y tabla de los cuatro modelos ordenada de mejor a peor, con MAPE, MAE y RMSE | `test_prediccion.py::test_comparacion_ordenada`, `test_evaluar_modelo`, `test_gui.py::test_tras_entrenar_se_ve_la_grafica_y_la_informacion` |
| CP-19 ★ | (+) | (Comprobación interna) | Los modelos se ajustan solo con el entrenamiento: el test no se ve hasta evaluar | `test_prediccion.py::test_no_entrena_con_datos_de_test`, `test_train_y_test_solapados` |
| CP-20 | (+) | Elige un modelo de la tabla y cambia "Ver" | Gráfica con la predicción como línea y la demanda observada como puntos, para todo el test, la última semana o el último día | `test_grafica_modelo.py::test_curva_y_puntos`, `test_gui.py::test_cambiar_el_periodo_de_la_grafica` |
| CP-21 | (+) | Pulsa "Descripción", "Método e hiperparámetros" y "Métrica general" | Tres ventanas con la descripción, el paso y la variable; el método y cada hiperparámetro; y la métrica general | `test_info_modelo.py` (todas), `test_gui.py::test_tras_entrenar_se_ve_la_grafica_y_la_informacion` |
| CP-22 ★ | (−) | Entrena con muy pocos datos (6 días) | Aviso "Modelos creados con avisos" con el motivo de cada modelo que falla; los demás se crean | `test_gui.py::test_modelos_que_no_se_pudieron_crear`, `test_prediccion.py::test_un_modelo_que_falla_no_para_la_comparacion` |
| CP-23 | (−) | Pulsa los botones de información sin modelo | "Todavía no hay ningún modelo..." | `test_gui.py::test_ventanas_de_informacion_sin_modelo`, `test_info_modelo.py::test_sin_modelo` |
| CP-24 ★ | (+) | Entrena con `Dataset_Optimizacion_Demanda.csv` y test de 30 días | El gradient boosting queda por debajo del 2 % de MAPE, el objetivo del cliente | `test_prediccion.py::TestConDatosReales::test_el_mejor_modelo_cumple_el_objetivo` (integración) |

### F5 · Predicciones

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-25 | (+) | En la pestaña Predicción, elige `12h` o `1D` y pulsa "Predecir demanda" | Tabla con un valor por hora y gráfica con la demanda real reciente y la prevista | `test_gui.py::test_predecir_muestra_tabla_y_grafica`, `test_prediccion.py::test_pronosticar` |
| CP-26 | (+) | Carga un modelo guardado y predice | La predicción sale con el modelo cargado | solo manual |
| CP-27 | (−) | Escribe un horizonte que no vale (`abc`, `0`, `-1D`) | "Error al predecir" con el motivo | `test_gui.py::test_predecir_con_horizonte_no_valido`, `test_prediccion.py::test_pronosticar_con_horizonte_no_valido` |
| CP-28 | (−) | Predice con un modelo sin entrenar o sin datos anteriores | Error que lo explica | `test_prediccion.py::test_pronosticar_sin_entrenar`, `test_pronosticar_sin_historia`, `test_predecir_sin_entrenar`, `test_pasos_no_validos` |

### F6 · Guardar y cargar modelos

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-29 | (+) | Guarda el modelo como `.joblib` o `.pkl` y vuelve a cargarlo (interfaz y consola) | "Modelo recuperado correctamente." con la descripción, el paso, la variable, los hiperparámetros y las métricas; el modelo predice igual que antes de guardarlo | `test_prediccion.py::test_guardar_y_cargar`, `test_guardar_y_cargar_con_pickle`, `test_main.py::TestMenu::test_cargar_modelo_desde_el_menu`, `test_gui.py::test_modelo_cargado_de_un_archivo` |
| CP-30 ★ | (−) | Carga un archivo corrupto, inexistente o que no es un modelo | Error claro y se puede elegir otro archivo; la aplicación sigue funcionando | `test_prediccion.py::test_cargar_archivo_corrupto`, `test_pickle_corrupto`, `test_cargar_archivo_inexistente`, `test_cargar_archivo_de_otra_cosa`, `TestConsola::test_cargar_reintenta_tras_un_error`, `test_main.py::TestMenu::test_error_y_reintento_al_cargar` |

### F7 · Visualizador de demanda

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-31 | (+) | En la pestaña Visualizador, carga un CSV con la demanda real y la programada | Se propone como ventana la última semana del archivo | `test_panel_visualizador.py::test_cargar_csv_crea_la_ventana`, `test_datos_demanda.py::test_por_defecto_son_los_ultimos_7_dias` |
| CP-32 ★ | (+) | Pulsa "Generar curva prevista" | Curva prevista para toda la ventana y cuatro gráficas (tres curvas sueltas y las tres juntas) | `test_panel_visualizador.py::test_generar_la_curva_prevista`, `test_datos_demanda.py::test_cubre_toda_la_ventana`, `test_visualizador.py::test_la_figura_tiene_cuatro_graficas` |
| CP-33 | (+) | Cambia la granularidad de una gráfica | Solo cambia esa gráfica | `test_panel_visualizador.py::test_cambiar_la_granularidad_de_una_grafica`, `test_visualizador.py::test_cada_grafica_usa_su_granularidad` |
| CP-34 | (+) | Mira la tabla de valores y pasa el ratón por una gráfica | Media, máxima y mínima de cada curva, desvíos respecto a la real y valores bajo el ratón | `test_datos_demanda.py::TestValores`, `test_panel_visualizador.py::test_valores_bajo_el_raton` |
| CP-35 | (−) | Genera la curva sin CSV, sin modelo o con fechas que no valen | Aviso que explica qué falta | `test_panel_visualizador.py::test_generar_sin_csv`, `test_generar_sin_modelo`, `test_ventana_no_valida` |
| CP-36 | (−) | Carga un CSV sin la columna `Programada` o con huecos | Se carga con un aviso; los huecos salen sombreados en gris | `test_panel_visualizador.py::test_csv_sin_programada`, `test_visualizador.py::test_los_huecos_se_sombrean`, `test_datos_demanda.py::TestAusencias` |

### F8 · Optimizador de modelos

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-37 | (+) | Abre la aplicación sin modelo; después entrena o carga uno | La pestaña Optimizador está deshabilitada hasta que hay un modelo, y entonces se habilita sola | `test_panel_optimizador.py::test_la_pestana_solo_se_habilita_con_un_modelo`, `test_tambien_se_habilita_al_cargar_un_modelo` |
| CP-38 ★ | (+) | Con las ventanas por defecto, pulsa "Optimizar con un CSV actualizado" | Se carga, se preprocesa y se separa; se muestran el número de incrementos, las filas de cada conjunto y la confirmación; después, la mejor configuración y la métrica general | `test_panel_optimizador.py::test_optimizar_hace_todo_seguido`, `test_optimizacion.py::TestSeparacionIncremental`, `TestOptimizacion` |
| CP-39 | (+) | Pulsa los botones de información y "Guardar modelo optimizado"; después cárgalo en la pestaña Modelos | Ventanas con los hiperparámetros optimizados y la métrica general; el archivo se carga como cualquier otro modelo | `test_panel_optimizador.py::test_ventanas_de_informacion_del_modelo_optimizado`, `test_guardar_y_volver_a_cargar_desde_modelos`, `test_optimizacion.py::test_guardar_y_cargar_el_modelo_optimizado` |
| CP-40 ★ | (+) | Optimiza con `Dataset_Optimizacion_Demanda.csv` | 8 incrementos y una configuración que no es peor en validación que la de partida | `test_optimizacion.py::test_optimizacion_con_el_dataset_del_campus` (integración) |
| CP-41 | (−) | Pon un entrenamiento inicial más largo que los datos | "No hay datos suficientes para hacer ni la separación inicial" y se cancela | `test_panel_optimizador.py::test_csv_sin_datos_suficientes_cancela`, `test_optimizacion.py::test_datos_insuficientes_cancela` |
| CP-42 | (−) | Elige un archivo que no es CSV, un tamaño que no vale o un número de configuraciones que no vale | Error con el motivo; nada se queda bloqueado | `test_panel_optimizador.py::test_archivo_que_no_es_un_csv`, `test_tamano_de_ventana_no_valido`, `test_numero_de_configuraciones_aleatorias_no_valido` |
| CP-43 | (−) | (Comprobación interna) Separar una serie que todavía tiene valores inexistentes | Error que pide terminar antes el preprocesado | `test_optimizacion.py::test_antes_hay_que_preprocesar` |
| CP-44 | (−) | Una configuración del modelo falla durante la búsqueda | Se anota el error y se sigue con las demás; si fallan todas, se avisa | `test_optimizacion.py::test_una_configuracion_que_falla_no_para_la_busqueda`, `test_si_fallan_todas_se_avisa` |

### F9 · Otras funcionalidades

| ID | Tipo | Acción del usuario | Resultado esperado | Prueba automática |
|---|---|---|---|---|
| CP-45 | (+) | Abre `python -m src.gui_minima`, escribe algo y pulsa el botón | Ventana con título, cuadro de texto y botón; el mensaje repite lo escrito | `test_gui_minima.py` (todas) |
| CP-46 | (+) | En la consola, recorre las opciones 1, 2 y 3 del menú | Crea los modelos, carga uno guardado y sale | `test_main.py::test_flujo_completo`, `TestMenu::test_crear_modelos_desde_el_menu`, `test_cargar_modelo_desde_el_menu` |
| CP-47 | (−) | En el menú de la consola, escribe una opción que no existe | "Opción no válida. Elige 1, 2 o 3." | `test_main.py::TestMenu::test_opcion_no_valida` |
| CP-48 | (+) | Pulsa "Modo oscuro" | Cambian los colores de la ventana y de todas las gráficas | solo manual |

## Casos más complicados

Son los que comprueban lo más difícil del proyecto, así que dejamos claro qué prueba demuestra cada uno.

**CP-19 · El modelo no ve el test.** Si el modelo se entrenara con los datos de test, el error saldría muy bajo y sería falso. `test_no_entrena_con_datos_de_test` comprueba que la última fecha con la que se ha entrenado el modelo es la última del entrenamiento, y `test_train_y_test_solapados`, que la evaluación se niega a empezar si las dos ventanas se solapan.

**CP-22 · Un modelo que falla no para a los demás.** Con pocos datos, algunos modelos no se pueden entrenar (la regresión necesita una semana de historia antes de cada valor). `test_un_modelo_que_falla_no_para_la_comparacion` mete a propósito un modelo que no se puede entrenar y comprueba que el otro se crea igual y que el que falla queda al final con su error. `test_modelos_que_no_se_pudieron_crear` lo comprueba en la interfaz: sale el aviso con el motivo y la gráfica de ese modelo explica por qué está vacía.

**CP-24 · El objetivo del cliente con datos reales.** `test_el_mejor_modelo_cumple_el_objetivo` entrena con el dataset de optimización hasta octubre de 2026 y comprueba que el gradient boosting baja del 2 % de MAPE en noviembre y que mejora al modelo ingenuo.

**CP-30 · Archivos corruptos.** pickle y joblib pueden fallar de muchas maneras al leer un archivo roto. Las pruebas cubren un archivo inexistente, uno con bytes aleatorios, un pickle cortado y uno que es válido pero no contiene un modelo de la aplicación; en todos se tiene que dar un mensaje claro y dejar elegir otro archivo.

**CP-32 · La curva prevista cubre toda la ventana.** Para predecir el principio de la ventana hacen falta datos anteriores, y cada día se tiene que predecir solo con lo que había antes. `test_cubre_toda_la_ventana` comprueba que hay un valor para cada paso de la ventana, sin huecos, y `test_con_ciclo_diario_el_ingenuo_acierta`, que con una demanda que se repite cada día el error es cero, es decir, que se usa la historia correcta.

**CP-38 · La validación cruzada con ventanas incrementales.** Es lo más delicado del optimizador, porque es fácil mezclar los conjuntos sin darse cuenta. `test_conjuntos_disjuntos_y_en_orden` y `test_la_validacion_va_justo_despues_del_entrenamiento` comprueban que en cada incremento los tres conjuntos van en orden, sin solaparse ni dejar huecos. `test_elige_la_mejor_configuracion_en_validacion` comprueba que se elige con la validación (en la demanda sintética, repetir la semana anterior es exacto y tiene que ganar). `test_metrica_general_es_la_media_del_test_de_los_incrementos` comprueba que la métrica general es esa media, y `test_el_modelo_final_usa_los_datos_mas_recientes`, que el modelo final se entrena hasta el final de la validación del último incremento.

**CP-40 · El optimizador con el dataset del campus.** `test_optimizacion_con_el_dataset_del_campus` hace la separación por defecto (8 incrementos) y la búsqueda en rejilla del Ridge con los datos reales, y comprueba que la configuración elegida no es peor en validación que la de partida.

## Criterios para dar las pruebas por buenas

- Pasan todas las pruebas automáticas, en local y en GitHub Actions.
- Todos los casos manuales dan el resultado esperado.
- Cualquier defecto encontrado está corregido, tiene una prueba automática que lo cubre y se ha repetido la ronda de pruebas después de corregirlo.
