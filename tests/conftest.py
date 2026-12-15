"""Utilidades comunes de las pruebas.

`raiz_tk` abre una ventana de tkinter de verdad para probar la interfaz. Si
tkinter no está instalado o no hay pantalla (por ejemplo, en GitHub
Actions), las pruebas que la usan se saltan en lugar de fallar.
"""
import gc

import pytest


@pytest.fixture
def raiz_tk():
    tk = pytest.importorskip("tkinter")
    try:
        raiz = tk.Tk()
    except tk.TclError:
        pytest.skip("No hay pantalla para abrir ventanas de tkinter.")
    raiz.withdraw()
    yield raiz
    raiz.destroy()
    # Se liberan ya los objetos de tkinter de esta ventana. Si no, Python puede
    # liberarlos más tarde desde el hilo de una tarea en segundo plano, y
    # tkinter avisa de que no se le puede llamar desde otro hilo.
    gc.collect()


@pytest.fixture
def dialogos(monkeypatch):
    """Sustituye los diálogos de tkinter para que las pruebas no se queden esperando.

    Devuelve un objeto con `archivos` (rutas que devolverá el diálogo de abrir
    archivo, en orden), `mensajes` (los mensajes mostrados, como
    (tipo, título, texto)) y `confirmar` (lo que se responde a las preguntas).
    """
    from tkinter import filedialog, messagebox

    class Dialogos:
        archivos: list = []
        mensajes: list = []
        confirmar = True

    estado = Dialogos()
    estado.archivos, estado.mensajes = [], []
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_k: estado.archivos.pop(0) if estado.archivos else "")
    for tipo in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(
            messagebox, tipo, lambda titulo, texto, _tipo=tipo, **_k: estado.mensajes.append((_tipo, titulo, texto))
        )
    monkeypatch.setattr(messagebox, "askyesno", lambda *_a, **_k: estado.confirmar)
    return estado
