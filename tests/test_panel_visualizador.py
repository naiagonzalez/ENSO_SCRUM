"""Pruebas del visualizador de demanda funcionando en una ventana (tarea #43).

Prueban el panel completo de la historia #4: cargar el CSV, generar la curva
prevista, cambiar la granularidad, leer los valores y los errores. Abren
tkinter de verdad, así que se saltan si no hay pantalla.
"""
import time

import pandas as pd
import pytest

from src import datos_demanda as dd
from src.prediccion import ModeloIngenuoEstacional
from tests.test_datos_demanda import escribir_csv

visualizador = pytest.importorskip("src.visualizador")


@pytest.fixture
def csv(tmp_path):
    return escribir_csv(tmp_path / "demanda.csv", dias=10)


@pytest.fixture
def estado(csv):
    modelo = ModeloIngenuoEstacional(temporada="1D").ajustar(dd.cargar_demanda(csv).historia)
    return {"modelo": modelo, "avisos": []}


@pytest.fixture
def panel(raiz_tk, dialogos, estado):
    from tkinter import ttk

    marco = ttk.Frame(raiz_tk)
    marco.pack()
    return visualizador.PanelVisualizadorDemanda(
        marco,
        obtener_modelo=lambda: estado["modelo"],
        obtener_descripcion=lambda: "Modelo de prueba",
        avisar=lambda texto, tipo: estado["avisos"].append((tipo, texto)),
    )


def cargar(panel, dialogos, ruta):
    dialogos.archivos.append(str(ruta))
    panel.accion_cargar_csv()


def generar(panel, raiz_tk):
    panel.accion_generar_curva()
    limite = time.monotonic() + 30
    while panel.generando and time.monotonic() < limite:
        raiz_tk.update()
        time.sleep(0.01)
    raiz_tk.update()
    assert not panel.generando


def test_cargar_csv_crea_la_ventana(panel, dialogos, csv, estado):
    cargar(panel, dialogos, csv)
    assert panel.entrada_desde.get() == "2025-03-06 00:00"
    assert panel.entrada_hasta.get() == "2025-03-12 23:45"
    assert "demanda.csv" in panel.lbl_csv.cget("text")
    filas = [panel.tabla_valores.item(i)["values"] for i in panel.tabla_valores.get_children()]
    assert [f[0] for f in filas] == ["Real", "Programada", "Prevista"]
    assert estado["avisos"][-1][0] == "ok"


def test_generar_la_curva_prevista(panel, dialogos, csv, raiz_tk, estado):
    cargar(panel, dialogos, csv)
    generar(panel, raiz_tk)
    assert len(panel.curva_prevista) == 672
    assert panel.dibujado["prevista"]
    assert "error medio 0 MW" in panel.lbl_desvio_prevista.cget("text")
    assert estado["avisos"][-1] == ("ok", "Curva prevista generada: 672 valores, del 06/03/2025 00:00 al 12/03/2025 23:45.")


def test_generar_sin_csv(panel, dialogos):
    panel.accion_generar_curva()
    assert dialogos.mensajes[-1][:2] == ("showwarning", "Faltan los datos")


def test_generar_sin_modelo(panel, dialogos, csv, estado):
    cargar(panel, dialogos, csv)
    estado["modelo"] = None
    panel.accion_generar_curva()
    assert dialogos.mensajes[-1][:2] == ("showwarning", "Falta el modelo")


@pytest.mark.parametrize(
    "desde, hasta, mensaje",
    [
        ("ayer", "2025-03-12 23:45", "no es válida"),
        ("2025-03-10", "2025-03-09", "posterior"),
        ("2025-03-03 06:00", "2025-03-05", "como pronto"),
    ],
)
def test_ventana_no_valida(panel, dialogos, csv, desde, hasta, mensaje):
    cargar(panel, dialogos, csv)
    for entrada, valor in ((panel.entrada_desde, desde), (panel.entrada_hasta, hasta)):
        entrada.delete(0, "end")
        entrada.insert(0, valor)
    panel.accion_generar_curva()
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Ventana temporal no válida")
    assert mensaje in texto
    assert not panel.generando


def test_cambiar_la_granularidad_de_una_grafica(panel, dialogos, csv):
    cargar(panel, dialogos, csv)
    assert len(panel.dibujado["real"]["real"]) == 7 * 24
    panel.combos_granularidad["real"].set("1 día")
    panel.accion_cambiar_granularidad("real")
    assert len(panel.dibujado["real"]["real"]) == 7
    assert len(panel.dibujado["programada"]["programada"]) == 7 * 24


def test_al_cambiar_de_modelo_se_quita_la_prevista(panel, dialogos, csv, raiz_tk, estado):
    cargar(panel, dialogos, csv)
    generar(panel, raiz_tk)
    estado["modelo"] = ModeloIngenuoEstacional(temporada="1D").ajustar(dd.cargar_demanda(csv).historia)
    panel.actualizar_modelo()
    assert panel.curva_prevista is None
    assert "vuelve a generar" in estado["avisos"][-1][1]


def test_valores_bajo_el_raton(panel, dialogos, csv):
    import matplotlib.dates as mdates

    cargar(panel, dialogos, csv)

    class Evento:
        inaxes = panel.ejes["superpuestas"]
        xdata = mdates.date2num(pd.Timestamp("2025-03-08 12:10"))

    panel._al_mover_raton(Evento())
    texto = panel.lbl_cursor.cget("text")
    assert texto.startswith("08/03/2025 12:00")
    # La gráfica superpuesta está a 1 hora: se lee la media de 12:00 a 12:59.
    assert "Real: 32 962 MW" in texto and "Programada: 32 762 MW" in texto
    assert "Prevista: sin dato" in texto


def test_csv_sin_programada(panel, dialogos, tmp_path):
    cargar(panel, dialogos, escribir_csv(tmp_path / "sin.csv", columnas=("Hora", "Real")))
    assert dialogos.mensajes[-1][:2] == ("showwarning", "Falta la demanda programada")
    textos = [t.get_text() for t in panel.ejes["programada"].texts]
    assert visualizador.TEXTO_SIN_PROGRAMADA in textos
    assert "no tiene esta columna" in panel.lbl_ausencias.cget("text")
