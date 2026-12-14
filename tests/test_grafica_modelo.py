"""Pruebas de la gráfica del modelo en la pestaña Modelos (tarea #34, historia #3).

Comprueban que se dibuja la curva predicha como línea y las observaciones
como puntos, y que la gráfica explica por qué está vacía cuando no hay nada
que dibujar (tarea #36).
"""
import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src import grafica_modelo  # noqa: E402
from src.data_loader import cargar_csv  # noqa: E402
from src.prediccion import ModeloIngenuoEstacional, ResultadoEvaluacion, evaluar_modelo, separar_train_test  # noqa: E402
from src.purificacion import purificar_serie  # noqa: E402
from tests.test_datos_demanda import escribir_csv  # noqa: E402


@pytest.fixture
def serie(tmp_path):
    serie, _ = purificar_serie(cargar_csv(escribir_csv(tmp_path / "demanda.csv", dias=12)))
    return serie


@pytest.fixture
def resultado(serie):
    train, test = separar_train_test(serie, "3D")
    return evaluar_modelo(ModeloIngenuoEstacional(temporada="1D"), train, test)


@pytest.fixture
def eje():
    return Figure().add_subplot()


def textos(eje):
    return [t.get_text() for t in eje.texts]


@pytest.mark.parametrize("periodo, pasos", [("Todo el test", 3 * 96), ("Última semana", 3 * 96), ("Último día", 96)])
def test_curva_y_puntos(eje, resultado, serie, periodo, pasos):
    prediccion, observado = grafica_modelo.dibujar_evaluacion(eje, resultado, serie, periodo)
    assert len(prediccion) == len(observado) == pasos
    assert len(eje.lines) == 1  # la curva predicha
    assert len(eje.collections) == 1  # los puntos observados
    assert len(eje.collections[0].get_offsets()) == pasos
    assert [t.get_text() for t in eje.get_legend().get_texts()] == ["Observado (Real)", "Predicción del modelo"]
    assert eje.get_title() == f"Ingenuo estacional (repetir la temporada anterior) · {periodo.lower()}"


def test_modelo_que_fallo(eje, resultado, serie):
    resultado.errores = ["Hacen falta más datos"]
    assert grafica_modelo.dibujar_evaluacion(eje, resultado, serie) is None
    assert "Este modelo no se pudo crear:\nHacen falta más datos" in textos(eje)


def test_sin_prediccion_del_test(eje, resultado, serie):
    resultado.prediccion_test = pd.Series(dtype=float)
    assert grafica_modelo.dibujar_evaluacion(eje, resultado, serie) is None
    assert grafica_modelo.TEXTO_MODELO_CARGADO in textos(eje)


def test_sin_observaciones(eje, resultado):
    assert grafica_modelo.dibujar_evaluacion(eje, resultado, None) is None
    assert grafica_modelo.TEXTO_SIN_OBSERVACIONES in textos(eje)


def test_resultado_de_otro_tipo_de_fuente(eje):
    vacio = ResultadoEvaluacion(
        modelo=ModeloIngenuoEstacional(), metricas_test={}, metricas_entrenamiento={},
        prediccion_test=pd.Series(dtype=float), horizonte="1 día",
        periodo_train=(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")),
        periodo_test=(pd.Timestamp("2025-01-03"), pd.Timestamp("2025-01-04")),
    )
    grafica_modelo.dibujar_evaluacion(eje, vacio, None)
    assert grafica_modelo.TEXTO_MODELO_CARGADO in textos(eje)
