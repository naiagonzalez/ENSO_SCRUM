"""Interfaz gráfica mínima con tkinter (historia #3, prueba de concepto).

Es la primera prueba que pide la historia #3 antes de hacer la interfaz de
verdad (`gui.py`): una ventana con título, un cuadro de texto donde el
usuario escribe algo y un botón que, al pulsarlo, muestra un mensaje.

Se abre con:

    python -m src.gui_minima
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

TITULO = "ENSO_SCRUM · Interfaz mínima"


def mensaje_para(texto: str) -> str:
    """Mensaje que se muestra al pulsar el botón, según lo que se haya escrito."""
    texto = texto.strip()
    if not texto:
        return "No has escrito nada. Escribe algo en el cuadro de texto y vuelve a pulsar el botón."
    return f"Has escrito: {texto}"


class VentanaMinima:
    """Ventana con título, un cuadro de texto y un botón."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title(TITULO)
        root.geometry("420x160")

        marco = ttk.Frame(root, padding=16)
        marco.pack(fill=tk.BOTH, expand=True)
        ttk.Label(marco, text="Escribe algo:").pack(anchor=tk.W)
        self.entrada = ttk.Entry(marco, width=40)
        self.entrada.pack(fill=tk.X, pady=(4, 12))
        self.entrada.focus_set()
        self.boton = ttk.Button(marco, text="Mostrar mensaje", command=self.accion_mostrar_mensaje)
        self.boton.pack(anchor=tk.W)
        root.bind("<Return>", lambda _evento: self.accion_mostrar_mensaje())

    def accion_mostrar_mensaje(self) -> str:
        mensaje = mensaje_para(self.entrada.get())
        messagebox.showinfo("Mensaje", mensaje)
        return mensaje


def ejecutar() -> None:
    root = tk.Tk()
    VentanaMinima(root)
    root.mainloop()


if __name__ == "__main__":
    ejecutar()
