"""Pruebas de la ventana principal (src/gui.py) que abren tkinter de verdad.

Cubren la selección de columnas de entrada y salida y la zona de la gráfica
del modelo (historia #3, tarea #30). Se saltan si no hay pantalla.
"""
import pytest

from tests.test_datos_demanda import escribir_csv

gui = pytest.importorskip("src.gui")


@pytest.fixture
def ventana(raiz_tk, dialogos):
    return gui.VentanaPrediccionDemanda(raiz_tk)


def cargar(ventana, dialogos, ruta):
    dialogos.archivos.append(str(ruta))
    ventana.accion_cargar_csv()


def test_al_cargar_se_proponen_hora_y_real(ventana, dialogos, tmp_path):
    cargar(ventana, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    assert ventana.combo_entrada.get() == "Hora"
    assert ventana.combo_salida.get() == "Real"
    assert list(ventana.combo_salida.cget("values")) == ["Real", "Prevista", "Programada"]
    assert ventana.serie.name == "Real"


def test_cambiar_la_salida_vuelve_a_preparar_los_datos(ventana, dialogos, tmp_path):
    cargar(ventana, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ventana.resultados = ["modelo viejo"]
    ventana.combo_salida.set("Programada")
    ventana.accion_cambiar_columnas()
    assert ventana.serie.name == "Programada"
    assert ventana.resultados == []
    assert "salida 'Programada'" in ventana.lbl_estado.cget("text")


def test_csv_sin_columna_de_fechas(ventana, dialogos, tmp_path):
    ruta = tmp_path / "sin_fechas.csv"
    ruta.write_text("Real,Programada\n1,2\n3,4\n")
    cargar(ventana, dialogos, ruta)
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Error al cargar el CSV")
    assert "ninguna columna con fechas" in texto
    assert ventana.datos is None


def test_la_grafica_del_modelo_empieza_vacia(ventana):
    textos = [t.get_text() for t in ventana.eje_modelo.texts]
    assert gui.TEXTO_GRAFICA_MODELO_VACIA in textos
