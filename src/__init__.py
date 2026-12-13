"""Paquete principal de ENSO_SCRUM para predicción de series temporales."""

from .data_loader import (
    cargar_csv,
    crear_variables_temporales,
    dividir_train_test,
    limpiar_columnas_numericas,
    preparar_fechas,
    separar_x_y,
    validar_columnas,
)

# La interfaz necesita tkinter, que no todas las instalaciones de Python
# traen (por ejemplo, Python de Homebrew sin python-tk). Si falta, el resto
# del paquete (consola, purificación, modelos y tests) sigue funcionando.
try:
    from .gui import VentanaPrediccionDemanda, ejecutar_gui
except ImportError:  # pragma: no cover - depende del sistema
    VentanaPrediccionDemanda = None
    ejecutar_gui = None
from .models import (
    calcular_metricas,
    entrenar_modelo,
    obtener_modelos_candidatos,
    predecir_y_evaluar,
    seleccionar_mejor_modelo,
    validar_arrays_prediccion,
)
from .persistence import (
    cargar_modelo,
    cargar_paquete_modelo,
    guardar_paquete_modelo,
    listar_modelos_guardados,
    reentrenar_modelo,
)

__all__ = [
    # data_loader
    "cargar_csv",
    "validar_columnas",
    "preparar_fechas",
    "limpiar_columnas_numericas",
    "crear_variables_temporales",
    "dividir_train_test",
    "separar_x_y",
    # models
    "validar_arrays_prediccion",
    "calcular_metricas",
    "obtener_modelos_candidatos",
    "entrenar_modelo",
    "predecir_y_evaluar",
    "seleccionar_mejor_modelo",
    # persistence
    "guardar_paquete_modelo",
    "cargar_paquete_modelo",
    "cargar_modelo",
    "listar_modelos_guardados",
    "reentrenar_modelo",
    # gui
    "VentanaPrediccionDemanda",
    "ejecutar_gui",
]