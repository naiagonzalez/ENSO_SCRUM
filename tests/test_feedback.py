"""Pruebas de la retroalimentación sobre el error de los modelos (src/feedback.py)."""
import math

import pytest

from src.feedback import (
    UMBRAL_EXCELENTE,
    UMBRAL_OBJETIVO,
    comparar_con_anterior,
    formatear_resumen,
    interpretar_metricas,
)


class TestInterpretarMetricas:
    @pytest.mark.parametrize(
        "mape, estado",
        [
            (0.8, "cumple"),
            (UMBRAL_EXCELENTE, "cumple"),
            (1.51, "limite"),
            (UMBRAL_OBJETIVO, "limite"),
            (2.01, "no_cumple"),
            (7.75, "no_cumple"),
        ],
    )
    def test_estado_segun_el_objetivo_del_cliente(self, mape, estado):
        resultado = interpretar_metricas({"mape": mape})
        assert resultado["estado"] == estado
        assert resultado["mape"] == pytest.approx(mape)

    def test_los_mensajes_dan_el_error(self):
        assert "1.89 %" in interpretar_metricas({"mape": 1.89})["mensaje"]
        assert "supera el objetivo" in interpretar_metricas({"mape": 3.0})["mensaje"]

    @pytest.mark.parametrize("mape", [None, math.nan, math.inf, "texto"])
    def test_sin_mape_valido(self, mape):
        resultado = interpretar_metricas({"mape": mape})
        assert resultado["estado"] == "sin_datos"
        assert resultado["mape"] is None

    def test_sin_clave_mape(self):
        assert interpretar_metricas({"mae": 10.0})["estado"] == "sin_datos"

    def test_umbrales_personalizados(self):
        resultado = interpretar_metricas({"mape": 2.5}, umbral_excelente=2.0, umbral_objetivo=3.0)
        assert resultado["estado"] == "limite"


class TestFormatearResumen:
    def test_muestra_las_metricas(self):
        texto = formatear_resumen({"mae": 565.7, "rmse": 804.6, "mape": 1.86})
        assert "MAE:  565.7000" in texto
        assert "MAPE: 1.8600 %" in texto

    def test_metricas_que_faltan(self):
        texto = formatear_resumen({"mape": math.nan})
        assert "MAPE: no disponible" in texto
        assert "MAE:  no disponible" in texto


class TestCompararConAnterior:
    def test_mejora(self):
        assert "mejora" in comparar_con_anterior({"mape": 1.8}, {"mape": 2.1})

    def test_empeora(self):
        assert "empeora" in comparar_con_anterior({"mape": 2.4}, {"mape": 2.1})

    def test_igual(self):
        assert "no ha cambiado" in comparar_con_anterior({"mape": 2.0}, {"mape": 2.0})

    def test_sin_datos_para_comparar(self):
        assert "No se pudo comparar" in comparar_con_anterior({"mape": 2.0}, {})
