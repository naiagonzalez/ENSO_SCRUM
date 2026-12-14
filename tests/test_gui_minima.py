"""Pruebas de la interfaz mínima de la historia #3 (src/gui_minima.py)."""
import pytest

gui_minima = pytest.importorskip("src.gui_minima")


def test_mensaje_con_texto():
    assert gui_minima.mensaje_para("  hola  ") == "Has escrito: hola"


def test_mensaje_sin_texto():
    assert "No has escrito nada" in gui_minima.mensaje_para("   ")


def test_la_ventana_tiene_titulo_cuadro_y_boton(raiz_tk, dialogos):
    ventana = gui_minima.VentanaMinima(raiz_tk)
    assert raiz_tk.title() == gui_minima.TITULO
    ventana.entrada.insert(0, "demanda")
    ventana.boton.invoke()
    assert dialogos.mensajes == [("showinfo", "Mensaje", "Has escrito: demanda")]
