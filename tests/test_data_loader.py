"""Pruebas de la carga de archivos CSV (src/data_loader.py, `cargar_csv`).

`cargar_csv` es la puerta de entrada de los datos en la consola, en la
interfaz y en el optimizador. Estas pruebas se añadieron con el plan de
pruebas de la historia #24 (tarea #50): cubren los casos negativos de la
carga, que hasta ahora solo se probaban de forma indirecta.
"""
import pytest

from src.data_loader import cargar_csv

CABECERA = "Hora,Real,Prevista,Programada\n"
FILAS = "2025-01-01 00:00,24620,25052,24805\n2025-01-01 00:05,24701,24943,24805\n"


def test_carga_un_csv_valido(tmp_path):
    ruta = tmp_path / "demanda.csv"
    ruta.write_text(CABECERA + FILAS)
    datos = cargar_csv(ruta)
    assert list(datos.columns) == ["Hora", "Real", "Prevista", "Programada"]
    assert len(datos) == 2 and datos["Real"].tolist() == [24620, 24701]


@pytest.mark.parametrize("separador", [";", "\t", "|"])
def test_detecta_otros_separadores(tmp_path, separador):
    ruta = tmp_path / "demanda.csv"
    ruta.write_text((CABECERA + FILAS).replace(",", separador))
    assert list(cargar_csv(ruta).columns) == ["Hora", "Real", "Prevista", "Programada"]


def test_acepta_tildes_en_latin_1(tmp_path):
    ruta = tmp_path / "demanda.csv"
    ruta.write_bytes("Hora,Demanda eléctrica\n2025-01-01 00:00,24620\n".encode("latin-1"))
    assert list(cargar_csv(ruta).columns) == ["Hora", "Demanda eléctrica"]


def test_archivo_que_no_existe(tmp_path):
    with pytest.raises(FileNotFoundError, match="No se encontró el archivo CSV"):
        cargar_csv(tmp_path / "no_existe.csv")


def test_extension_no_valida(tmp_path):
    ruta = tmp_path / "demanda.xlsx"
    ruta.write_text(CABECERA + FILAS)
    with pytest.raises(ValueError, match="se esperaba un archivo con extensión .csv"):
        cargar_csv(ruta)


def test_archivo_vacio(tmp_path):
    ruta = tmp_path / "vacio.csv"
    ruta.write_text("")
    with pytest.raises(ValueError, match="Archivo corrupto: el archivo CSV está vacío"):
        cargar_csv(ruta)


def test_solo_con_espacios(tmp_path):
    ruta = tmp_path / "espacios.csv"
    ruta.write_text("   \n\n")
    with pytest.raises(ValueError, match="Archivo corrupto"):
        cargar_csv(ruta)


def test_solo_la_cabecera(tmp_path):
    ruta = tmp_path / "cabecera.csv"
    ruta.write_text(CABECERA)
    with pytest.raises(ValueError, match="no tiene columnas o filas válidas"):
        cargar_csv(ruta)


def test_una_carpeta_no_es_un_csv(tmp_path):
    carpeta = tmp_path / "carpeta.csv"
    carpeta.mkdir()
    with pytest.raises(ValueError, match="Archivo corrupto"):
        cargar_csv(carpeta)
