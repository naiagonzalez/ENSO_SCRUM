"""Pruebas del diseño del visualizador de demanda (tarea #38).

Solo se prueba la parte que no necesita abrir ventanas: la figura con las
cuatro gráficas y las opciones de granularidad. La ventana en sí necesita
una pantalla y se prueba a mano.
"""
import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

visualizador = pytest.importorskip("src.visualizador")


def test_la_figura_tiene_cuatro_graficas():
    figura, ejes = visualizador.crear_figura()
    assert len(figura.axes) == 4
    assert list(ejes) == ["real", "programada", "prevista", "superpuestas"]


def test_cada_grafica_tiene_su_titulo_y_sus_ejes():
    _, ejes = visualizador.crear_figura()
    for nombre, eje in ejes.items():
        assert eje.get_title() == visualizador.GRAFICAS[nombre]
        assert eje.get_xlabel() == "Hora"
        assert eje.get_ylabel() == "Demanda (MW)"


def test_las_graficas_empiezan_vacias_con_un_aviso():
    _, ejes = visualizador.crear_figura()
    for eje in ejes.values():
        assert not eje.lines
        assert visualizador.TEXTO_SIN_DATOS in [t.get_text() for t in eje.texts]


def test_hay_color_para_cada_curva():
    assert set(visualizador.COLORES) == {"real", "programada", "prevista"}


@pytest.mark.parametrize("texto, frecuencia", list(visualizador.GRANULARIDADES.items()))
def test_las_granularidades_son_frecuencias_validas(texto, frecuencia):
    assert pd.Timedelta(frecuencia) > pd.Timedelta(0)
    serie = pd.Series(range(288), index=pd.date_range("2026-11-01", periods=288, freq="5min"))
    assert len(serie.resample(frecuencia).mean()) >= 1


def test_granularidad_inicial_valida():
    assert visualizador.GRANULARIDAD_INICIAL in visualizador.GRANULARIDADES
