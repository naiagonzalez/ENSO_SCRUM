"""Pruebas de las gráficas del visualizador de demanda (tareas #38, #40 y #42).

Solo se prueba la parte que no necesita abrir ventanas: la figura con las
cuatro gráficas, las opciones de granularidad y el dibujo de las curvas. La
ventana en sí necesita una pantalla y se prueba a mano. Los datos (#39 y
#41) se prueban en test_datos_demanda.py.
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


def curvas_de_prueba(con_prevista: bool = True) -> dict:
    indice = pd.date_range("2026-01-25", periods=2 * 288, freq="5min")
    real = pd.Series(30000.0, index=indice, name="Real")
    return {
        "real": real,
        "programada": (real - 200).rename("Programada"),
        "prevista": (real + 100).rename("Prevista") if con_prevista else None,
    }


@pytest.mark.parametrize("frecuencia, puntos", [("5min", 576), ("1h", 48), ("1D", 2)])
def test_cada_grafica_usa_su_granularidad(frecuencia, puntos):
    _, ejes = visualizador.crear_figura()
    dibujado = visualizador.dibujar_grafica(ejes["real"], "real", curvas_de_prueba(), frecuencia)
    assert len(ejes["real"].lines) == 1
    assert len(ejes["real"].lines[0].get_xdata()) == puntos
    assert len(dibujado["real"]) == puntos


def test_la_superpuesta_tiene_las_tres_curvas_con_leyenda():
    _, ejes = visualizador.crear_figura()
    visualizador.dibujar_grafica(ejes["superpuestas"], "superpuestas", curvas_de_prueba(), "1h")
    eje = ejes["superpuestas"]
    assert [linea.get_label() for linea in eje.lines] == ["Real", "Programada", "Prevista"]
    assert [linea.get_color() for linea in eje.lines] == list(visualizador.COLORES.values())
    assert eje.get_legend() is not None


def test_sin_curva_prevista_se_avisa():
    _, ejes = visualizador.crear_figura()
    dibujado = visualizador.dibujar_grafica(ejes["prevista"], "prevista", curvas_de_prueba(False), "1h")
    assert dibujado == {}
    assert not ejes["prevista"].lines
    assert visualizador.TEXTO_SIN_PREVISTA in [t.get_text() for t in ejes["prevista"].texts]


def test_sin_datos_la_grafica_queda_vacia():
    _, ejes = visualizador.crear_figura()
    vacias = {"real": None, "programada": None, "prevista": None}
    visualizador.dibujar_grafica(ejes["superpuestas"], "superpuestas", vacias, "1h")
    assert visualizador.TEXTO_SIN_DATOS in [t.get_text() for t in ejes["superpuestas"].texts]


def test_los_huecos_se_sombrean():
    curvas = curvas_de_prueba()
    curvas["real"] = curvas["real"].copy()
    curvas["real"].iloc[10:20] = float("nan")
    _, ejes = visualizador.crear_figura()
    visualizador.dibujar_grafica(ejes["real"], "real", curvas, "1h")
    assert len(ejes["real"].patches) == 1
    assert "Sin dato" in [t.get_text() for t in ejes["real"].get_legend().get_texts()]


def test_sin_huecos_no_hay_sombra():
    _, ejes = visualizador.crear_figura()
    visualizador.dibujar_grafica(ejes["real"], "real", curvas_de_prueba(), "1h")
    assert not ejes["real"].patches
    assert ejes["real"].get_legend() is None


@pytest.mark.parametrize(
    "nombre, curvas, tiene_programada, esperado",
    [
        ("programada", "con_datos", False, "TEXTO_SIN_PROGRAMADA"),
        ("prevista", "sin_prevista", True, "TEXTO_SIN_PREVISTA"),
        ("real", "vacias", True, "TEXTO_SIN_DATOS"),
    ],
)
def test_cada_grafica_explica_por_que_esta_vacia(nombre, curvas, tiene_programada, esperado):
    opciones = {
        "con_datos": curvas_de_prueba(),
        "sin_prevista": curvas_de_prueba(False),
        "vacias": {"real": None, "programada": None, "prevista": None},
    }
    elegidas = dict(opciones[curvas])
    if not tiene_programada:
        elegidas["programada"] = elegidas["programada"] * float("nan")
    _, ejes = visualizador.crear_figura()
    visualizador.dibujar_grafica(ejes[nombre], nombre, elegidas, "1h", tiene_programada)
    assert getattr(visualizador, esperado) in [t.get_text() for t in ejes[nombre].texts]


def test_curva_cargada_pero_vacia_en_la_ventana():
    curvas = curvas_de_prueba()
    curvas["programada"] = curvas["programada"] * float("nan")
    _, ejes = visualizador.crear_figura()
    visualizador.dibujar_grafica(ejes["programada"], "programada", curvas, "1h")
    assert "No hay datos de la demanda programada" in ejes["programada"].texts[0].get_text()
