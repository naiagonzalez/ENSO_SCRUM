"""Pruebas del flujo de consola del subsistema de previsión (src/main.py)."""
import numpy as np
import pandas as pd
import pytest

from src import main


def escribir_csv(ruta, dias=28, huecos=0):
    horas = pd.date_range("2025-03-03", periods=dias * 96, freq="15min")
    minuto = horas.hour * 60 + horas.minute
    real = 28000 + 5000 * np.sin(2 * np.pi * (minuto - 360) / 1440) - 3000 * (horas.day_of_week >= 5)
    datos = pd.DataFrame({"Hora": horas.strftime("%Y-%m-%d %H:%M"), "Real": real.round()})
    if huecos:
        datos.loc[datos.index[100:100 + huecos], "Real"] = np.nan
    datos.to_csv(ruta, index=False)
    return ruta


def respuestas(*valores):
    cola = list(valores)
    return lambda _mensaje: cola.pop(0)


@pytest.fixture
def mensajes():
    return []


def test_flujo_completo(tmp_path, mensajes):
    csv = escribir_csv(tmp_path / "demanda.csv", huecos=3)
    modelo = tmp_path / "modelo.joblib"
    codigo = main.ejecutar(
        respuestas(str(csv), "5", "s", "7D", "", "s", str(modelo)),
        mensajes.append,
    )
    texto = "\n".join(mensajes)
    assert codigo == 0
    assert "Primeras 5 de" in texto
    assert "Valores inexistentes detectados: 3" in texto
    assert "[Éxito] Preprocesado completado" in texto
    assert "[OK] Separación realizada correctamente." in texto
    assert "[OK] Modelos creados" in texto
    assert "MAPE entrenamiento" in texto
    assert "El error medio" in texto
    assert "Modelo recuperado correctamente." in texto
    assert modelo.exists()


def test_reintenta_si_el_csv_no_existe(tmp_path, mensajes):
    csv = escribir_csv(tmp_path / "demanda.csv")
    codigo = main.ejecutar(
        respuestas(str(tmp_path / "no_existe.csv"), str(csv), "7D", "", "n"),
        mensajes.append,
    )
    assert codigo == 0
    assert any("[Error]" in m for m in mensajes)


def test_separacion_imposible_y_reintento(tmp_path, mensajes):
    csv = escribir_csv(tmp_path / "demanda.csv")
    codigo = main.ejecutar(
        respuestas(str(csv), "40D", "", "s", "7D", "", "n"),
        mensajes.append,
    )
    assert codigo == 0
    assert any("Se cancela la separación" in m for m in mensajes)


def test_salir_sin_cargar(mensajes):
    assert main.ejecutar(respuestas(""), mensajes.append) == 1
