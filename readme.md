Modelado y Simulación — Raíces e Integración (Streamlit)

App Streamlit para cálculo de raíces (Newton numérico/SymPy, Punto fijo, Aitken Δ², Bisección) e integración (Newton–Cotes, Gauss-Legendre y Monte Carlo 1D/2D con IC editable, media/varianza/σ/error estándar). Incluye teclado matemático y π como número.

Requisitos

Python 3.9+

pip

Instalación (sin Docker)
# 1) Clonar
git clone https://github.com/<tu-usuario>/<tu-repo>.git
cd <tu-repo>

# 2) (Opcional) Crear y activar un entorno virtual
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3) Instalar dependencias
pip install -r requirements.txt
# (si no tenés requirements.txt)
# pip install streamlit numpy pandas matplotlib sympy

Ejecución
streamlit run ModeladoSystem.py
# si 'streamlit' no se reconoce:
# python -m streamlit run ModeladoSystem.py


Abrí el navegador en: http://localhost:8501

Opciones útiles

Cambiar puerto:

streamlit run ModeladoSystem.py --server.port 8501

Detener: Ctrl + C en la terminal.