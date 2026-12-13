"""Subsistema de previsión de demanda en modo consola (historia #1).

Recorre los pasos de la historia uno detrás de otro:
    1. Cargar el CSV (si falla, explica el motivo y deja elegir otro archivo)
       y enseñar las primeras filas.
    2. Purificar los datos y decidir qué hacer con los valores inexistentes
       con un menú, con confirmación y mensaje de éxito.
    3. Separar en entrenamiento y test con ventanas temporales que elige el
       usuario.
    4. Crear y evaluar los modelos, con su error de entrenamiento y de test,
       y decir si el mejor cumple el objetivo de error del cliente.
    5. Guardar el mejor modelo, si el usuario quiere.

Se ejecuta desde la carpeta del proyecto con:
    python src/main.py          (o también: python -m src.main)
Para abrir la interfaz gráfica: python -m src.gui
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    # Permite ejecutar "python src/main.py" además de "python -m src.main".
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data_loader import cargar_csv  # noqa: E402
from src.feedback import interpretar_metricas  # noqa: E402
from src.prediccion import (  # noqa: E402
    cargar_modelo,
    crear_y_evaluar_modelos,
    describir_modelo,
    guardar_modelo,
    separar_desde_consola,
    tabla_resultados,
)
from src.purificacion import (  # noqa: E402
    menu_consola_inexistentes,
    purificar_serie,
    vista_previa,
)

Entrada = Callable[[str], str]
Salida = Callable[[str], None]


def pedir_csv(entrada: Entrada = input, salida: Salida = print) -> tuple[pd.DataFrame, str] | None:
    """Pide la ruta del CSV hasta que se pueda leer. Vacío para salir."""
    while True:
        ruta = entrada("\nRuta del archivo CSV (vacío para salir): ").strip().strip('"')
        if not ruta:
            return None
        try:
            datos = cargar_csv(ruta)
        except (FileNotFoundError, ValueError) as exc:
            salida(f"[Error] {exc}")
            continue
        salida(f"[OK] Archivo cargado: {Path(ruta).name}")
        salida(vista_previa(datos))
        return datos, ruta


def preprocesar(datos: pd.DataFrame, entrada: Entrada = input, salida: Salida = print) -> pd.Series | None:
    """Purifica la serie y deja que el usuario trate los valores inexistentes."""
    try:
        serie, informe = purificar_serie(datos, metodo_inexistentes=None)
    except ValueError as exc:
        salida(f"[Error en el preprocesado] {exc}")
        return None
    salida("\n--- Purificación de los datos ---")
    salida(informe.resumen())
    return menu_consola_inexistentes(serie, entrada, salida)


def crear_modelos(
    train: pd.Series,
    test: pd.Series,
    salida: Salida = print,
):
    salida("\nCreando y evaluando los modelos (puede tardar unos segundos)...")
    resultados = crear_y_evaluar_modelos(train, test)
    tabla = tabla_resultados(resultados).drop(columns="error").round(2)
    salida(f"\n--- Comparación de modelos (predicción a {resultados[0].horizonte} vista) ---")
    salida(tabla.to_string(index=False))
    for fallido in (r for r in resultados if r.errores):
        salida(f"[Aviso] No se pudo crear {fallido.nombre}: {fallido.errores[0]}")
    mejor = resultados[0]
    salida(f"\n[OK] Modelos creados. El mejor es: {mejor.nombre}")
    salida(f"Hiperparámetros: {mejor.modelo.hiperparametros()}")
    salida(interpretar_metricas(mejor.metricas_test)["mensaje"])
    return mejor


def ejecutar(entrada: Entrada = input, salida: Salida = print) -> int:
    """Flujo completo. Devuelve 0 si termina bien y 1 si el usuario sale antes."""
    salida("=== ENSO_SCRUM · Subsistema de previsión de demanda ===")

    cargado = pedir_csv(entrada, salida)
    if cargado is None:
        salida("Hasta luego.")
        return 1
    datos, _ = cargado

    serie = preprocesar(datos, entrada, salida)
    if serie is None:
        return 1

    # La separación solo se hace con los datos ya preprocesados.
    while True:
        separacion = separar_desde_consola(serie, entrada, salida)
        if separacion is not None:
            break
        if entrada("¿Quieres probar con otros tamaños? (s/n): ").strip().lower() != "s":
            return 1
    train, test = separacion

    try:
        mejor = crear_modelos(train, test, salida)
    except Exception as exc:
        salida(f"[Error al crear los modelos] {exc}")
        return 1

    if entrada("\n¿Guardar el mejor modelo? (s/n): ").strip().lower() == "s":
        ruta = entrada("Ruta del archivo (por ejemplo models/modelo_demanda.joblib): ").strip() or "models/modelo_demanda.joblib"
        try:
            destino = guardar_modelo(mejor, ruta)
        except OSError as exc:
            salida(f"[Error al guardar] {exc}")
        else:
            salida(f"[OK] Modelo guardado en {destino}")
            # Se vuelve a cargar para comprobar que el archivo guardado funciona.
            salida(describir_modelo(cargar_modelo(destino)))
    salida("\nProceso terminado.")
    return 0


if __name__ == "__main__":
    sys.exit(ejecutar())
