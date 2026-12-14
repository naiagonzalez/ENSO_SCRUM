"""Pruebas de las ventanas de información del modelo (tarea #35, historia #3)."""
import pytest

from src.data_loader import cargar_csv
from src.info_modelo import (
    SIN_MODELO,
    informacion_modelo,
    texto_descripcion,
    texto_metodo,
    texto_metrica,
)
from src.prediccion import ModeloIngenuoEstacional, cargar_modelo, evaluar_modelo, guardar_modelo, separar_train_test
from src.purificacion import purificar_serie
from tests.test_datos_demanda import escribir_csv


@pytest.fixture
def resultado(tmp_path):
    serie, _ = purificar_serie(cargar_csv(escribir_csv(tmp_path / "demanda.csv")))
    train, test = separar_train_test(serie, "2D")
    return evaluar_modelo(ModeloIngenuoEstacional(temporada="1D"), train, test)


@pytest.fixture
def paquete(resultado, tmp_path):
    return cargar_modelo(guardar_modelo(resultado, tmp_path / "modelo.joblib"))


def test_misma_informacion_venga_de_entrenar_o_de_un_archivo(resultado, paquete):
    assert informacion_modelo(resultado) == informacion_modelo(paquete)


def test_sin_modelo():
    with pytest.raises(ValueError, match=SIN_MODELO):
        informacion_modelo(None)


def test_descripcion(resultado):
    texto = texto_descripcion(informacion_modelo(resultado))
    assert texto.startswith("Ingenuo estacional (repetir la temporada anterior) (pandas).")
    assert texto.count("Variable observada") == 1
    assert "Variable observada: Real" in texto
    assert "Paso temporal: 15 minutos" in texto
    assert "Datos de test: del 2025-03-11 00:00 al 2025-03-12 23:45" in texto


def test_metodo_e_hiperparametros(resultado):
    texto = texto_metodo(informacion_modelo(resultado))
    assert "Método: Ingenuo estacional" in texto
    assert "Librería: pandas" in texto
    assert "  - temporada: 1 día" in texto


def test_metodo_sin_hiperparametros(paquete):
    paquete["hiperparametros"] = {}
    assert "no tiene hiperparámetros" in texto_metodo(informacion_modelo(paquete))


def test_metrica_general(resultado):
    texto = texto_metrica(informacion_modelo(resultado))
    assert texto.startswith("Métrica general (MAPE en test, a 1 día vista): 0,00 %")
    assert "MAE en test: 0 MW" in texto
    assert "cumple el objetivo" in texto


def test_metrica_sin_evaluacion(paquete):
    paquete["metricas_test"] = {}
    assert "no tiene métricas de test" in texto_metrica(informacion_modelo(paquete))
