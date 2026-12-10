from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


class AppPrediccionSeries(tk.Tk):
    """Interfaz gráfica base para gestionar datos, modelos y reentrenamiento."""

    def __init__(self) -> None:
        super().__init__()
        self.title("ENSO_SCRUM - Predicción de Series Temporales")
        self.geometry("760x520")
        self.minsize(640, 420)

        self.ruta_csv: Path | None = None
        self.ruta_modelo: Path | None = None
        self.modelo_actual = None
        self.metrica_actual: float | None = None

        self._construir_interfaz()

    def _construir_interfaz(self) -> None:
        marco_principal = ttk.Frame(self, padding=16)
        marco_principal.pack(fill="both", expand=True)

        ttk.Label(
            marco_principal,
            text="Predicción de Series Temporales (Demanda / Renovables)",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w", pady=(0, 12))

        # --- Bloque de acciones ---
        marco_botones = ttk.LabelFrame(marco_principal, text="Acciones", padding=12)
        marco_botones.pack(fill="x", pady=(0, 12))

        fila_1 = ttk.Frame(marco_botones)
        fila_1.pack(fill="x", pady=(0, 8))

        ttk.Button(fila_1, text="1. Cargar CSV", command=self.accion_cargar_csv).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(
            fila_1, text="2. Entrenar y validar", command=self.accion_entrenar_modelo
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            fila_1, text="3. Guardar modelo", command=self.accion_guardar_modelo
        ).pack(side="left")

        fila_2 = ttk.Frame(marco_botones)
        fila_2.pack(fill="x")

        ttk.Button(
            fila_2, text="4. Cargar modelo", command=self.accion_cargar_modelo
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            fila_2,
            text="5. Reentrenar con nuevos datos",
            command=self.accion_reentrenar_modelo,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            fila_2, text="Limpiar registro", command=self.limpiar_registro
        ).pack(side="right")

        # --- Métrica general del modelo optimizado ---
        marco_metrica = ttk.LabelFrame(
            marco_principal, text="Métrica general del modelo optimizado", padding=12
        )
        marco_metrica.pack(fill="x", pady=(0, 12))

        self.var_metrica = tk.StringVar(value="Sin calcular todavía")
        ttk.Label(
            marco_metrica,
            textvariable=self.var_metrica,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        # --- Registro / consola visual ---
        marco_log = ttk.LabelFrame(marco_principal, text="Estado y resultados", padding=12)
        marco_log.pack(fill="both", expand=True)

        self.texto_log = tk.Text(marco_log, wrap="word", height=12, state="disabled")
        scrollbar = ttk.Scrollbar(marco_log, orient="vertical", command=self.texto_log.yview)
        self.texto_log.configure(yscrollcommand=scrollbar.set)

        self.texto_log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def registrar_mensaje(self, mensaje: str) -> None:
        self.texto_log.configure(state="normal")
        self.texto_log.insert("end", f"• {mensaje}\n")
        self.texto_log.see("end")
        self.texto_log.configure(state="disabled")

    def limpiar_registro(self) -> None:
        self.texto_log.configure(state="normal")
        self.texto_log.delete("1.0", "end")
        self.texto_log.configure(state="disabled")

    def accion_cargar_csv(self) -> None:
        archivo = filedialog.askopenfilename(
            title="Seleccionar archivo CSV de series temporales",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not archivo:
            return
        self.ruta_csv = Path(archivo)
        self.registrar_mensaje(f"CSV seleccionado: {self.ruta_csv}")
        # Aquí se conectará con las funciones de src/data_loader.py

    def accion_entrenar_modelo(self) -> None:
        if not self.ruta_csv:
            messagebox.showwarning("Falta CSV", "Primero selecciona un archivo CSV.")
            return
        # Aquí se conectará con src/data_loader.py y src/models.py
        self.metrica_actual = 0.0
        self.var_metrica.set(f"Métrica general (ejemplo): {self.metrica_actual:.4f}")
        self.registrar_mensaje(
            "Entrenamiento y validación ejecutados (conecta aquí tu función de src/models.py)."
        )

    def accion_guardar_modelo(self) -> None:
        archivo = filedialog.asksaveasfilename(
            title="Guardar modelo entrenado",
            initialdir="models",
            defaultextension=".joblib",
            filetypes=[("Modelo guardado", "*.joblib"), ("Todos los archivos", "*.*")],
        )
        if not archivo:
            return
        self.ruta_modelo = Path(archivo)
        self.registrar_mensaje(f"Modelo guardado en: {self.ruta_modelo} (conecta src/persistence.py).")

    def accion_cargar_modelo(self) -> None:
        archivo = filedialog.askopenfilename(
            title="Cargar modelo guardado",
            initialdir="models",
            filetypes=[("Modelo guardado", "*.joblib"), ("Todos los archivos", "*.*")],
        )
        if not archivo:
            return
        self.ruta_modelo = Path(archivo)
        self.registrar_mensaje(f"Modelo cargado desde: {self.ruta_modelo} (conecta src/persistence.py).")

    def accion_reentrenar_modelo(self) -> None:
        archivo_csv = filedialog.askopenfilename(
            title="Seleccionar CSV con nuevos datos para reentrenar",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not archivo_csv:
            return
        self.ruta_csv = Path(archivo_csv)
        self.registrar_mensaje(
            f"Reentrenando con nuevos datos de {self.ruta_csv} (conecta src/persistence.py y src/models.py)."
        )


def lanzar_gui() -> None:
    """Inicia la ventana principal de la aplicación."""
    app = AppPrediccionSeries()
    app.mainloop()


if __name__ == "__main__":
    lanzar_gui()