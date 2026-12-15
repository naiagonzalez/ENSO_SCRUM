"""Pruebas de la pestaña "5. Optimizador" (src/panel_optimizador.py, historia #5).

Abren la ventana principal de verdad y recorren las tareas #47 y #48: la
pestaña se habilita sola cuando hay modelo, el botón hace todo seguido
(cargar, preprocesar, separar y optimizar), se ven los incrementos y la
confirmación, y el modelo optimizado se puede consultar, guardar y volver a
cargar desde la pestaña Modelos. Se saltan si no hay pantalla.
"""
import time

import pytest

from tests.test_datos_demanda import escribir_csv

gui = pytest.importorskip("src.gui")
panel_optimizador = pytest.importorskip("src.panel_optimizador")


@pytest.fixture
def ventana(raiz_tk, dialogos):
    return gui.VentanaPrediccionDemanda(raiz_tk)


def esperar(raiz_tk, condicion, segundos=120):
    limite = time.monotonic() + segundos
    while condicion() and time.monotonic() < limite:
        raiz_tk.update()
        time.sleep(0.01)
    raiz_tk.update()


def entrenar(ventana, raiz_tk, dialogos, ruta):
    dialogos.archivos.append(str(ruta))
    ventana.accion_cargar_csv()
    ventana.entrada_test.delete(0, "end")
    ventana.entrada_test.insert(0, "2D")
    ventana.accion_entrenar()
    esperar(raiz_tk, lambda: ventana.trabajando)


def elegir(ventana, estimador="ridge"):
    fila = next(i for i, r in enumerate(ventana.resultados) if getattr(r.modelo, "estimador", "") == estimador)
    ventana.tabla_modelos.selection_set(ventana.tabla_modelos.get_children()[fila])
    ventana._al_elegir_modelo()


def poner_ventanas(panel, entrenamiento="14D", validacion="2D", test="2D", avance="7D"):
    for clave, valor in zip(("entrenamiento", "validacion", "test", "avance"), (entrenamiento, validacion, test, avance)):
        panel.entradas[clave].delete(0, "end")
        panel.entradas[clave].insert(0, valor)


def optimizar(panel, raiz_tk, dialogos, ruta):
    dialogos.archivos.append(str(ruta))
    panel.accion_optimizar()
    esperar(raiz_tk, lambda: panel.trabajando)


@pytest.fixture
def con_modelo(ventana, raiz_tk, dialogos, tmp_path):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv", dias=14))
    elegir(ventana)
    return ventana


def test_la_pestana_solo_se_habilita_con_un_modelo(ventana, raiz_tk, dialogos, tmp_path):
    assert ventana.pestanas.tab(gui.PESTANA_OPTIMIZADOR, "state") == "disabled"
    assert ventana.panel_optimizador.lbl_modelo.cget("text") == panel_optimizador.SIN_MODELO
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv", dias=14))
    assert ventana.pestanas.tab(gui.PESTANA_OPTIMIZADOR, "state") == "normal"
    assert ventana.panel_optimizador.lbl_modelo.cget("text") == ventana._descripcion_modelo_activo()


def test_tambien_se_habilita_al_cargar_un_modelo(ventana, raiz_tk, dialogos, tmp_path):
    from src.prediccion import ModeloIngenuoEstacional, evaluar_modelo, guardar_modelo, separar_train_test
    from tests.test_prediccion import demanda_sintetica

    train, test = separar_train_test(demanda_sintetica(dias=14), "2D")
    ruta = guardar_modelo(evaluar_modelo(ModeloIngenuoEstacional("1D"), train, test), tmp_path / "m.joblib")
    dialogos.archivos.append(str(ruta))
    ventana.accion_cargar_modelo()
    assert ventana.pestanas.tab(gui.PESTANA_OPTIMIZADOR, "state") == "normal"


def test_optimizar_hace_todo_seguido(con_modelo, raiz_tk, dialogos, tmp_path):
    panel = con_modelo.panel_optimizador
    poner_ventanas(panel)
    optimizar(panel, raiz_tk, dialogos, escribir_csv(tmp_path / "actualizado.csv", dias=32))

    # Separación: número de incrementos, filas de cada conjunto y confirmación.
    assert len(panel.incrementos) == 3
    assert "Separación realizada correctamente. Número total de incrementos: 3" in panel.lbl_separacion.cget("text")
    filas = [panel.tabla_incrementos.item(f, "values") for f in panel.tabla_incrementos.get_children()]
    assert [fila[1] for fila in filas] == ["1344", "2016", "2688"]
    assert all(fila[2] == fila[3] == "192" for fila in filas)

    # Optimización terminada y botones de resultados activos.
    assert dialogos.mensajes[-1][:2] == ("showinfo", "Optimización terminada")
    assert panel.optimizacion is not None and panel.optimizacion.n_incrementos == 3
    assert "Mejor configuración: alpha=" in panel.lbl_resultado.cget("text")
    assert all(b.instate(["!disabled"]) for b in panel.botones_resultado)
    assert panel.barra_progreso.cget("value") == 100


def test_ventanas_de_informacion_del_modelo_optimizado(con_modelo, raiz_tk, dialogos, tmp_path):
    panel = con_modelo.panel_optimizador
    poner_ventanas(panel)
    optimizar(panel, raiz_tk, dialogos, escribir_csv(tmp_path / "actualizado.csv", dias=32))
    panel.accion_info_descripcion()
    panel.accion_info_metodo()
    panel.accion_info_metrica()
    descripcion, metodo, metrica = (m[2] for m in dialogos.mensajes[-3:])
    assert "Paso temporal: 15 minutos" in descripcion and "Modelo optimizado con 3 incrementos" in descripcion
    assert "Búsqueda en rejilla (Grid Search), 8 configuraciones probadas" in metodo
    assert "Hiperparámetros optimizados (todos):" in metodo and "  - alpha:" in metodo
    assert metrica.startswith("Métrica general (MAPE medio en el test de los 3 incrementos")


def test_guardar_y_volver_a_cargar_desde_modelos(con_modelo, raiz_tk, dialogos, tmp_path, monkeypatch):
    from tkinter import filedialog

    panel = con_modelo.panel_optimizador
    poner_ventanas(panel)
    optimizar(panel, raiz_tk, dialogos, escribir_csv(tmp_path / "actualizado.csv", dias=32))
    destino = tmp_path / "optimizado.pkl"
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_k: str(destino))
    panel.accion_guardar()
    assert destino.exists() and dialogos.mensajes[-1][1] == "Guardado"

    dialogos.archivos.append(str(destino))
    con_modelo.accion_cargar_modelo()
    assert con_modelo.paquete_cargado["optimizacion"]["n_incrementos"] == 3
    con_modelo.accion_info_metrica()
    assert dialogos.mensajes[-1][2].startswith("Métrica general (MAPE medio en el test de los 3 incrementos")


def test_csv_sin_datos_suficientes_cancela(con_modelo, raiz_tk, dialogos, tmp_path):
    panel = con_modelo.panel_optimizador
    poner_ventanas(panel, entrenamiento="30D")
    optimizar(panel, raiz_tk, dialogos, escribir_csv(tmp_path / "corto.csv", dias=10))
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Error en la optimización")
    assert "No hay datos suficientes para hacer ni la separación inicial" in texto
    assert texto.count("Se cancela el proceso.") == 1
    assert panel.lbl_separacion.cget("text").startswith("No se ha podido separar")
    assert panel.optimizacion is None and not panel.trabajando


def test_archivo_que_no_es_un_csv(con_modelo, raiz_tk, dialogos, tmp_path):
    ruta = tmp_path / "datos.txt"
    ruta.write_text("hola")
    optimizar(con_modelo.panel_optimizador, raiz_tk, dialogos, ruta)
    assert dialogos.mensajes[-1][1] == "Error en la optimización"
    assert "extensión .csv" in dialogos.mensajes[-1][2]


def test_tamano_de_ventana_no_valido(con_modelo, raiz_tk, dialogos, tmp_path):
    panel = con_modelo.panel_optimizador
    poner_ventanas(panel, validacion="una semana")
    optimizar(panel, raiz_tk, dialogos, escribir_csv(tmp_path / "actualizado.csv", dias=32))
    assert "'una semana' no es un tamaño válido para la ventana de validación" in dialogos.mensajes[-1][2]


def test_numero_de_configuraciones_aleatorias_no_valido(con_modelo, dialogos):
    panel = con_modelo.panel_optimizador
    panel.combo_busqueda.set("Búsqueda aleatoria (Random Search)")
    panel.entrada_aleatorios.delete(0, "end")
    panel.entrada_aleatorios.insert(0, "cero")
    panel.accion_optimizar()
    assert dialogos.mensajes[-1][1] == "Opciones no válidas"
    assert "has escrito 'cero'" in dialogos.mensajes[-1][2]


def test_sin_optimizar_no_hay_informacion(con_modelo, dialogos):
    con_modelo.panel_optimizador.accion_info_metrica()
    assert dialogos.mensajes[-1] == ("showwarning", "Sin modelo optimizado", panel_optimizador.SIN_OPTIMIZAR)
