# Trabajo Práctico N° 2 · Procesamiento de Imágenes I

Tecnicatura Universitaria en Inteligencia Artificial · FCEIA · Universidad Nacional de Rosario  
Procesamiento de Imágenes I (IA 4.4) · 2026, 2° semestre

**Integrantes:** Josías Calabozo, Ismael Darruiz, Sebastián Di Carlo, Sharo Giuntoli

El trabajo resuelve los dos problemas de la [consigna](docs/TUIA_PDI_TP2_2026_C2.pdf): detección y conteo de monedas/dados, y detección de patentes con segmentación de caracteres en las doce imágenes de la carpeta `datos/Patentes`.

## Estructura

```text
.
├── src/          Código fuente
├── datos/        Imágenes y pistas de la cátedra
├── resultados/   Salidas generadas por los scripts
├── docs/         Consigna e informe
└── README.md
```

## Requisitos e instalación

- Python 3.14
- numpy 2.5.2
- opencv-contrib-python 5.0.0.93
- matplotlib 3.11.1

En Windows, con el lanzador `py` de python.org (Git Bash):

```bash
py -3.14 -m venv .venv
source .venv/Scripts/activate
python -m pip install numpy==2.5.2 opencv-contrib-python==5.0.0.93 matplotlib==3.11.1
```

En PowerShell, activar con `.venv\Scripts\Activate.ps1`. En Linux o macOS, crear el entorno con `python3.14 -m venv .venv` y activarlo con `source .venv/bin/activate`.

## Ejecución

Desde la raíz del repositorio:

```bash
python src/problema1_monedas_dados.py
python src/problema2_patentes.py
```

Los scripts leen `datos/` y generan `resultados/`. En cada etapa imprimen sus resultados y muestran una figura en una ventana, que también guardan; el script sigue al cerrarla. El primero tarda alrededor de un minuto.

## Documentación

- [Informe PDF](docs/informe.pdf)
- [Fuente del informe](docs/informe.md)
