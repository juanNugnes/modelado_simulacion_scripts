# numerical_methods_streamlit.py
import ast, io, re, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import sympy as sp
from numpy.polynomial.legendre import leggauss

st.set_page_config(page_title="Métodos Numéricos: Raíces e Integración",
                   page_icon="🧮", layout="centered")

# ==============================
# Utilidades: cuantiles, normalización y evaluación segura
# ==============================

def norm_ppf(p: float) -> float:
    """Cuantil de N(0,1) para 0<p<1 (aprox de Peter J. Acklam)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p debe estar en (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                 ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    q = p - 0.5
    r = q*q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

PI_NUM = "3.141592653589793"

SAFE_FUNCS = {
    "pi": math.pi, "e": math.e,
    "abs": np.abs, "sqrt": np.sqrt,
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "exp": np.exp, "log": np.log, "log10": np.log10,
    "sign": np.sign, "floor": np.floor, "ceil": np.ceil,
    "pow": np.power
}

class UnsafeExpression(Exception):
    pass

def _validate_ast(node: ast.AST) -> None:
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.FloorDiv, ast.Mod,
        ast.USub, ast.UAdd, ast.Call, ast.Name, ast.Constant, ast.Attribute,
        ast.Tuple, ast.List
    )
    if not isinstance(node, allowed):
        raise UnsafeExpression(f"Nodo AST no permitido: {type(node).__name__}")
    for child in ast.iter_child_nodes(node):
        _validate_ast(child)

def normalize_expr(s: str) -> str:
    """Normaliza texto 'en español' y símbolos cómodos para expresiones."""
    s = s.replace('^', '**')
    s = re.sub(r'\bsen\b', 'sin', s)
    s = re.sub(r'\bln\s*\(', 'log(', s)
    s = re.sub(r'\blogaritmo\s*\(', 'log(', s)
    s = re.sub(r'\braiz\s*\(', 'sqrt(', s, flags=re.IGNORECASE)
    s = re.sub(r'√\s*\(', 'sqrt(', s)                      # √(algo) -> sqrt(algo)
    s = re.sub(r'√\s*([A-Za-z0-9_.]+)', r'sqrt(\1)', s)    # √x -> sqrt(x)
    return s

def normalize_scalar(s: str) -> str:
    s = normalize_expr(s)
    s = re.sub(r'\bpi\b', PI_NUM, s)
    return s

def eval_scalar(text: str) -> float:
    expr = normalize_scalar(text.strip())
    if expr == "":
        raise ValueError("Campo vacío.")
    try:
        tree = ast.parse(expr, mode="eval"); _validate_ast(tree)
        code = compile(tree, "<scalar>", "eval")
        val = eval(code, {"__builtins__": {}}, SAFE_FUNCS)
        return float(val)
    except Exception as e:
        raise ValueError(f"Expresión escalar inválida: {e}")

def make_function(expr: str):
    expr = normalize_expr(expr)
    try:
        tree = ast.parse(expr, mode="eval"); _validate_ast(tree)
        code = compile(tree, "<expr>", "eval")
    except Exception as e:
        raise ValueError(f"Expresión inválida: {e}")
    def f(x):
        env = {"x": x}; env.update(SAFE_FUNCS)
        return eval(code, {"__builtins__": {}}, env)
    return f

def make_function_2d(expr: str):
    expr = normalize_expr(expr)
    try:
        tree = ast.parse(expr, mode="eval"); _validate_ast(tree)
        code = compile(tree, "<expr2d>", "eval")
    except Exception as e:
        raise ValueError(f"Expresión 2D inválida: {e}")
    def f(x, y):
        env = {"x": x, "y": y}; env.update(SAFE_FUNCS)
        return eval(code, {"__builtins__": {}}, env)
    return f

def make_sympy_functions(expr: str):
    x = sp.symbols('x')
    try:
        f_expr = sp.sympify(normalize_expr(expr))
    except Exception as e:
        raise ValueError(f"Expresión inválida para SymPy: {e}")
    f_prime_expr = sp.diff(f_expr, x)
    f = sp.lambdify(x, f_expr, 'numpy')
    f_prime = sp.lambdify(x, f_prime_expr, 'numpy')
    return f, f_prime, f_expr, f_prime_expr

def numeric_derivative(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2.0 * h)

# ==============================
# Helpers UI
# ==============================
def text_input_state(key: str, label: str, default: str):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.text_input(label, key=key)

def render_keyboard(target_key: str, label: str = "⌨️ Teclado"):
    """Teclado compacto (π inserta su valor numérico)."""
    def add_tok(tok):
        cur = st.session_state.get(target_key, "") or ""
        if tok == "^": tok = "**"
        if tok == "π": tok = PI_NUM
        if tok == "√(": tok = "sqrt("
        st.session_state[target_key] = cur + tok

    with st.expander(label):
        cols = st.columns(10)
        btns = ["log(", "ln(", "sin(", "cos(", "tan(", "√(", "(", ")", "x", "y"]
        for i, b in enumerate(btns):
            with cols[i % 10]:
                st.button(b, use_container_width=True, on_click=add_tok, args=(b,),
                          key=f"k_{target_key}_{b}_{i}")
        cols2 = st.columns(5)
        for i, b in enumerate(["π", "abs(", "exp(", "floor(", "ceil("]):
            with cols2[i % 5]:
                st.button(b, use_container_width=True, on_click=add_tok, args=(b,),
                          key=f"k2_{target_key}_{b}_{i}")
        st.caption("Tips: `sen→sin`, `ln→log`, `raiz(`/`√(`→`sqrt(`, `a^b→a**b`, `π` inserta 3.141592653589793.")

def scalar_input_with_pi(label: str, key: str, default: str):
    if key not in st.session_state:
        st.session_state[key] = default
    def insert_pi():
        cur = st.session_state.get(key, "") or ""
        st.session_state[key] = cur + PI_NUM
    c1, c2 = st.columns([4, 1])
    with c1:
        st.text_input(label, key=key)
    with c2:
        st.button("π", key=f"btn_pi_{key}", help="Insertar 3.141592653589793",
                  on_click=insert_pi)
    return st.session_state[key]

# ==============================
# Raíces (métodos)
# ==============================
def newton_numeric(f, x0, tol=1e-6, max_iter=50, h=1e-6):
    steps, x = [], float(x0)
    for i in range(1, int(max_iter) + 1):
        fx, dfx = f(x), numeric_derivative(f, x, h=h)
        if not (np.isfinite(fx) and np.isfinite(dfx)):
            return {"converged": False, "message": "f(x) o f'(x) no es finito.", "steps": steps}
        if abs(dfx) < 1e-14:
            return {"converged": False, "message": "Derivada ~0. No se puede continuar.", "steps": steps}
        x_new = x - fx/dfx
        steps.append({"Iteración": i, "x": x, "f(x)": fx, "f'(x)": dfx,
                      "x_nuevo": x_new, "Error abs": abs(x_new-x)})
        if abs(x_new - x) < tol:
            return {"converged": True, "root": x_new, "steps": steps,
                    "message": f"Newton (numérico) convergió en {i} iteraciones."}
        x = x_new
    return {"converged": False, "message": "Newton (numérico) no convergió.", "steps": steps}

def newton_sympy(expr, x0, tol=1e-6, max_iter=50):
    f, f_prime, f_expr, f_prime_expr = make_sympy_functions(expr)
    steps, x = [], float(x0)
    for i in range(1, int(max_iter) + 1):
        fx, dfx = f(x), f_prime(x)
        if not (np.isfinite(fx) and np.isfinite(dfx)):
            return {"converged": False, "message": "f(x) o f'(x) no es finito.", "steps": steps}
        if dfx == 0:
            return {"converged": False, "message": f"Derivada cero en x={x}.", "steps": steps}
        x_new = x - fx/dfx
        abs_err = abs(x_new-x); rel_err = abs((x_new-x)/(x_new if x_new != 0 else 1.0))
        steps.append({"Iteración": i, "x": x, "f(x)": fx, "f'(x)": dfx,
                      "x_nuevo": x_new, "Error abs": abs_err, "Error rel": rel_err})
        if abs_err < tol:
            return {"converged": True, "root": x_new, "steps": steps,
                    "message": f"Newton (SymPy) convergió en {i} iteraciones.",
                    "f_expr": f_expr, "f_prime_expr": f_prime_expr}
        x = x_new
    return {"converged": False, "message": "Newton (SymPy) no convergió.", "steps": steps}

def fixed_point(g, x0, tol=1e-6, max_iter=50):
    steps, x = [], float(x0)
    for i in range(1, int(max_iter) + 1):
        gx = g(x)
        if not np.isfinite(gx):
            return {"converged": False, "message": "g(x) no es finito.", "steps": steps}
        steps.append({"Iteración": i, "x": x, "g(x)": gx, "x_nuevo": gx, "|Δ|": abs(gx-x)})
        if abs(gx - x) < tol:
            return {"converged": True, "root": gx, "steps": steps,
                    "message": f"Punto fijo convergió en {i} iteraciones."}
        x = gx
    return {"converged": False, "message": "Punto fijo no convergió.", "steps": steps}

def fixed_point_aitken(g, x0, tol=1e-6, max_iter=50):
    steps, x_hist, x = [], [float(x0)], float(x0)
    for i in range(1, int(max_iter) + 1):
        x1 = g(x)
        if not np.isfinite(x1):
            return {"converged": False, "message": "g(x) no es finito.", "steps": steps}
        xA = None
        if i >= 2:
            x_n = x_hist[-1]
            x2 = g(x1)
            if np.isfinite(x2):
                denom = (x2 - 2.0*x1 + x_n)
                if abs(denom) > 1e-15:
                    xA = x_n - ((x1 - x_n)**2)/denom
        steps.append({"Iteración": i, "x": x, "g(x)": x1, "x_nuevo": x1,
                      "|Δ|": abs(x1-x), "x^Aitken": xA})
        if abs(x1 - x) < tol:
            return {"converged": True, "root": x1, "steps": steps,
                    "message": f"Punto fijo (Aitken Δ²: cálculo) convergió en {i} iteraciones."}
        if xA is not None and (abs(xA - x) < tol or abs(xA - x1) < tol):
            return {"converged": True, "root": xA, "steps": steps,
                    "message": f"Punto fijo (Aitken Δ²: cálculo) convergió por Aitken en {i} iteraciones."}
        x_hist.append(x1); x = x1
    return {"converged": False, "message": "Punto fijo (Aitken) no convergió.", "steps": steps}

def bisection(f, a, b, tol=1e-6, max_iter=50):
    fa, fb = f(a), f(b); steps = []
    if not (np.isfinite(fa) and np.isfinite(fb)):
        return {"converged": False, "message": "f(a) o f(b) no es finito.", "steps": steps}
    if fa * fb > 0:
        return {"converged": False, "message": "f(a) y f(b) deben tener signos opuestos.", "steps": steps}
    left, right = float(a), float(b)
    for i in range(1, int(max_iter) + 1):
        mid = 0.5*(left+right); fm = f(mid)
        steps.append({"Iteración": i, "a": left, "b": right, "m": mid,
                      "f(a)": f(left), "f(b)": f(right), "f(m)": fm})
        if abs(fm) < tol or 0.5*(right-left) < tol:
            return {"converged": True, "root": mid, "steps": steps,
                    "message": f"Bisección convergió en {i} iteraciones."}
        if f(left)*fm < 0: right = mid
        else: left = mid
    return {"converged": False, "message": "Bisección alcanzó el máximo de iteraciones sin converger.",
            "steps": steps}

# ==============================
# Integración determinista
# ==============================
def trapecio_simple(f, a, b):
    return (b-a)*0.5*(f(a)+f(b))

def trapecio_compuesto(f, a, b, n):
    h=(b-a)/n; x=np.linspace(a,b,n+1); y=f(x)
    return (h/2.0)*(y[0]+2.0*np.sum(y[1:n])+y[-1])

def simpson_13_simple(f, a, b):
    m=0.5*(a+b)
    return (b-a)/6.0*(f(a)+4.0*f(m)+f(b))

def simpson_13_compuesto(f, a, b, n):
    if n % 2:
        raise ValueError("Para Simpson 1/3 compuesta, n debe ser par.")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    S = y[0] + y[-1] + 4.0 * np.sum(y[1:n:2]) + 2.0 * np.sum(y[2:n-1:2])
    return (h / 3.0) * S

def simpson_38_simple(f, a, b):
    h=(b-a)/3.0; x1,x2=a+h,a+2.0*h
    return (3.0*h/8.0)*(f(a)+3.0*f(x1)+3.0*f(x2)+f(b))

def simpson_38_compuesto(f, a, b, n):
    if n%3:
        raise ValueError("Para Simpson 3/8 compuesta, n debe ser múltiplo de 3.")
    h=(b-a)/n; x=np.linspace(a,b,n+1); y=f(x)
    S = y[0] + y[-1] + 3.0*np.sum(y[1:n:3]) + 3.0*np.sum(y[2:n:3]) + 2.0*np.sum(y[3:n-1:3])
    return (3.0*h/8.0) * S

def rectangulo_medio_compuesto(f, a, b, n):
    h=(b-a)/n; xm=np.linspace(a+h/2.0,b-h/2.0,n)
    return h*np.sum(f(xm))

def gauss_legendre(f, a, b, puntos=8):
    nodes, weights = leggauss(puntos)
    t=0.5*(nodes+1)*(b-a)+a
    return 0.5*(b-a)*np.sum(weights*f(t))

# ==============================
# Monte Carlo (con estadísticos)
# ==============================
def mc_hit_or_miss(f, a, b, N, seed=None):
    rng = np.random.default_rng(seed)
    xs_dense = np.linspace(a, b, 2000)
    ys_dense = np.nan_to_num(f(xs_dense))
    y_min, y_max = min(0.0, float(np.min(ys_dense))), max(0.0, float(np.max(ys_dense)))

    xs = rng.uniform(a, b, N)
    ys = rng.uniform(y_min, y_max, N)
    fx = np.nan_to_num(f(xs))
    success = ((ys >= 0) & (ys <= fx)) | ((ys <= 0) & (ys >= fx))

    rect_area = (b - a) * (y_max - y_min)
    samples = rect_area * success.astype(float)   # cada muestra del estimador

    xbar = float(np.mean(samples))
    var = float(np.var(samples, ddof=1)) if N > 1 else 0.0
    std = float(math.sqrt(var)) if N > 1 else 0.0
    stderr = float(std / math.sqrt(N)) if N > 1 else 0.0
    cum_est = np.cumsum(samples) / np.arange(1, N+1)

    return {
        "estimate": xbar, "xbar": xbar,
        "variance": var, "std": std, "stderr": stderr,
        "xs": xs, "ys": ys, "success": success,
        "y_min": y_min, "y_max": y_max, "cum_est": cum_est
    }

def mc_promedio(f, a, b, N, seed=None):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(a, b, N)
    fx = np.nan_to_num(f(xs))

    L = (b - a)
    samples = L * fx
    xbar = float(np.mean(samples))
    var = float(np.var(samples, ddof=1)) if N > 1 else 0.0
    std = float(math.sqrt(var)) if N > 1 else 0.0
    stderr = float(std / math.sqrt(N)) if N > 1 else 0.0

    # referencias sobre f(x)
    fx_mean = float(np.mean(fx))
    fx_var  = float(np.var(fx, ddof=1)) if N > 1 else 0.0
    fx_std  = float(math.sqrt(fx_var)) if N > 1 else 0.0

    cum_est = np.cumsum(samples) / np.arange(1, N+1)

    return {
        "estimate": xbar, "xbar": xbar,
        "variance": var, "std": std, "stderr": stderr,
        "fx_mean": fx_mean, "fx_var": fx_var, "fx_std": fx_std,
        "xs": xs, "fx": fx, "cum_est": cum_est
    }

def mc2d_promedio(fxy, ax, bx, ay, by, N, seed=None):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(ax, bx, N)
    ys = rng.uniform(ay, by, N)
    vals = np.nan_to_num(fxy(xs, ys))

    A = (bx - ax) * (by - ay)
    samples = A * vals
    xbar = float(np.mean(samples))
    var = float(np.var(samples, ddof=1)) if N > 1 else 0.0
    std = float(math.sqrt(var)) if N > 1 else 0.0
    stderr = float(std / math.sqrt(N)) if N > 1 else 0.0

    # referencias sobre f(x,y)
    f_mean = float(np.mean(vals))
    f_var  = float(np.var(vals, ddof=1)) if N > 1 else 0.0
    f_std  = float(math.sqrt(f_var)) if N > 1 else 0.0

    return {
        "estimate": xbar, "xbar": xbar,
        "variance": var, "std": std, "stderr": stderr,
        "f_mean": f_mean, "f_var": f_var, "f_std": f_std,
        "xs": xs, "ys": ys, "vals": vals, "area": A
    }

# ==============================
# Gráficos
# ==============================
def plot_fx(f, xmin, xmax, steps=None, iters_key_x="x", title="f(x)"):
    xs = np.linspace(xmin, xmax, 600); ys = f(xs)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, ys, label="f(x)"); ax.axhline(0, linewidth=1); ax.axvline(0, linewidth=1)
    if steps:
        x_points = np.array([s[iters_key_x] for s in steps], dtype=float); y_points = f(x_points)
        ax.scatter(x_points, y_points, label="Iteraciones", s=28)
    ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title(title); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
    st.pyplot(fig)

def plot_gx(g, xmin, xmax, steps=None, title="g(x) vs y=x"):
    xs = np.linspace(xmin, xmax, 600); ys = g(xs)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, ys, label="g(x)"); ax.plot(xs, xs, "--", label="y = x", linewidth=1)
    if steps:
        x_points = np.array([s["x"] for s in steps], dtype=float); y_points = g(x_points)
        ax.scatter(x_points, y_points, label="Iteraciones", s=28)
    ax.set_xlabel("x"); ax.set_ylabel("g(x)"); ax.set_title(title); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
    st.pyplot(fig)

def plot_integrand(f, a, b, n=None, sample_points=None, title="Integración numérica"):
    xs = np.linspace(a, b, 600); ys = f(xs)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, ys, label="f(x)"); ax.axhline(0, linewidth=1); ax.axvline(0, linewidth=1)
    if sample_points is not None and len(sample_points) > 0:
        ax.scatter(sample_points, f(np.array(sample_points)), label="Puntos", s=28)
    ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title(title); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
    st.pyplot(fig)

def plot_mc_scatter(xs, ys, success, f, a, b, y_min, y_max, title):
    xs_dense = np.linspace(a, b, 600); ys_dense = f(xs_dense)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs_dense, ys_dense, label="f(x)"); ax.axhline(0, linewidth=1); ax.axvline(0, linewidth=1)
    if len(xs) > 0:
        ax.scatter(xs[~success], ys[~success], s=12, alpha=0.6, label="Fallidos")
        ax.scatter(xs[success], ys[success], s=12, alpha=0.6, label="Éxitos")
    ax.set_xlim(a, b); ax.set_ylim(y_min, y_max)
    ax.set_title(title); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
    st.pyplot(fig)

def plot_convergence(cum_values, true_ref=None, title="Convergencia de la estimación"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(cum_values, linewidth=1.5, label="Estimación acumulada")
    if true_ref is not None:
        ax.axhline(true_ref, linestyle="--", linewidth=1, label="Referencia")
    ax.set_xlabel("Muestras"); ax.set_ylabel("Estimación")
    ax.set_title(title); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
    st.pyplot(fig)

# ==============================
# UI
# ==============================
st.title("🧮 Métodos Numéricos: Raíces e Integración (+ Aitken + Monte Carlo 2D)")

modo = st.selectbox("Elegí el tipo de problema", ["Raíces", "Integración"], key="sel_modo")

with st.sidebar:
    st.header("Gráfico")
    xmin = st.number_input("x mínimo", value=-3.0, step=0.5, format="%.3f")
    xmax = st.number_input("x máximo", value=3.0, step=0.5, format="%.3f")
    auto_range = st.checkbox("Ajuste de rango automático (según iteraciones)", value=True, key="auto_rng")

# -------------------------------
# RAÍCES
# -------------------------------
if modo == "Raíces":
    method = st.selectbox("Método", ["Newton (numérico)", "Newton (SymPy)",
                                     "Punto fijo", "Punto fijo (+ Aitken Δ²: cálculo)",
                                     "Bisección"], key="sel_metodo_raices")

    if method == "Newton (numérico)":
        expr_f = text_input_state("expr_root_newton_num", "f(x) =", "x**3 - x - 4")
        render_keyboard("expr_root_newton_num", "⌨️ Teclado para f(x)")
        x0_txt = scalar_input_with_pi("Valor inicial x₀ (expresión)", "x0_newton_num", "1.0")
        tol = st.number_input("Tolerancia", value=1e-6, step=1e-6, format="%.10f", key="tol_newton_num")
        max_iter = st.number_input("Máximo de iteraciones", value=50, min_value=1, step=1, key="it_newton_num")
        if st.button("▶️ Ejecutar", key="btn_run_newton_num"):
            try:
                x0 = eval_scalar(x0_txt)
                f = make_function(expr_f)
                res = newton_numeric(f, x0, tol=tol, max_iter=max_iter); steps=res.get("steps", [])
                root, msg = res.get("root"), res.get("message","")
                st.info((msg + (f"  |  Raíz ≈ **{root:.10f}**" if root is not None else "")) or "Listo.")
                if steps:
                    df = pd.DataFrame(steps)
                    st.dataframe(df.style.format({"x":"{:.6f}","f(x)":"{:.6e}","f'(x)":"{:.6e}",
                                                  "x_nuevo":"{:.6f}","Error abs":"{:.3e}"}),
                                  use_container_width=True, hide_index=True)
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV", data=csv_buf.getvalue(),
                                       file_name="newton_numerico.csv", mime="text/csv", key="dl_newton_num")
                    xmn, xmx = (min(xmin, *[s["x"] for s in steps])-0.5,
                                max(xmax, *[s["x"] for s in steps])+0.5) if auto_range and steps else (float(xmin), float(xmax))
                    plot_fx(f, xmn, xmx, steps=steps, iters_key_x="x", title="Newton (numérico)")
            except Exception as e: st.error(f"Error: {e}")

    elif method == "Newton (SymPy)":
        expr_f = text_input_state("expr_root_newton_sym", "f(x) =", "x**3 - sin(x) - 5")
        render_keyboard("expr_root_newton_sym", "⌨️ Teclado para f(x)")
        x0_txt = scalar_input_with_pi("Valor inicial x₀ (expresión)", "x0_newton_sym", "2.0")
        tol = st.number_input("Tolerancia", value=1e-8, step=1e-8, format="%.10f", key="tol_newton_sym")
        max_iter = st.number_input("Máximo de iteraciones", value=100, min_value=1, step=1, key="it_newton_sym")
        if st.button("▶️ Ejecutar", key="btn_run_newton_sym"):
            try:
                x0 = eval_scalar(x0_txt)
                res = newton_sympy(expr_f, x0, tol=tol, max_iter=max_iter); steps=res.get("steps", [])
                root, msg = res.get("root"), res.get("message","")
                st.info((msg + (f"  |  Raíz ≈ **{root:.10f}**" if root is not None else "")) or "Listo.")
                if "f_expr" in res and "f_prime_expr" in res:
                    st.caption(f"f(x) = `{sp.simplify(res['f_expr'])}`\n\nf'(x) = `{sp.simplify(res['f_prime_expr'])}`")
                if steps:
                    df = pd.DataFrame(steps)
                    st.dataframe(df.style.format({"x":"{:.8f}","f(x)":"{:.6e}","f'(x)":"{:.6e}",
                                                  "x_nuevo":"{:.8f}","Error abs":"{:.3e}","Error rel":"{:.3e}"}),
                                  use_container_width=True, hide_index=True)
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV", data=csv_buf.getvalue(),
                                       file_name="newton_sympy.csv", mime="text/csv", key="dl_newton_sym")
                    f_np, _, _, _ = make_sympy_functions(expr_f)
                    xmn, xmx = (min(xmin, *[s["x"] for s in steps])-0.5,
                                max(xmax, *[s["x"] for s in steps])+0.5) if auto_range and steps else (float(xmin), float(xmax))
                    plot_fx(f_np, xmn, xmx, steps=steps, iters_key_x="x", title="Newton (SymPy)")
            except Exception as e: st.error(f"Error: {e}")

    elif method == "Punto fijo":
        expr_g = text_input_state("expr_root_g", "g(x) =", "cos(x)")
        render_keyboard("expr_root_g", "⌨️ Teclado para g(x)")
        x0_txt = scalar_input_with_pi("Valor inicial x₀ (expresión)", "x0_pf", "0.5")
        tol = st.number_input("Tolerancia", value=1e-6, step=1e-6, format="%.10f", key="tol_pf")
        max_iter = st.number_input("Máximo de iteraciones", value=50, min_value=1, step=1, key="it_pf")
        if st.button("▶️ Ejecutar", key="btn_run_fixed"):
            try:
                x0 = eval_scalar(x0_txt)
                g = make_function(expr_g); res = fixed_point(g, x0, tol=tol, max_iter=max_iter); steps=res.get("steps", [])
                root, msg = res.get("root"), res.get("message","")
                st.info((msg + (f"  |  Punto fijo ≈ **{root:.10f}**" if root is not None else "")) or "Listo.")
                if steps:
                    df = pd.DataFrame(steps)
                    st.dataframe(df.style.format({"x":"{:.6f}","g(x)":"{:.6e}","x_nuevo":"{:.6f}","|Δ|":"{:.3e}"}),
                                  use_container_width=True, hide_index=True)
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV", data=csv_buf.getvalue(),
                                       file_name="punto_fijo.csv", mime="text/csv", key="dl_pf")
                    def g_np(xx): return make_function(expr_g)(xx)
                    xmn, xmx = (min(xmin, *[s["x"] for s in steps])-0.5,
                                max(xmax, *[s["x"] for s in steps])+0.5) if auto_range and steps else (float(xmin), float(xmax))
                    plot_gx(g_np, xmn, xmx, steps=steps, title="Punto fijo: g(x) vs y=x")
            except Exception as e: st.error(f"Error: {e}")

    elif method == "Punto fijo (+ Aitken Δ²: cálculo)":
        expr_g = text_input_state("expr_root_gA", "g(x) =", "cos(x)")
        render_keyboard("expr_root_gA", "⌨️ Teclado para g(x)")
        x0_txt = scalar_input_with_pi("Valor inicial x₀ (expresión)", "x0_pf_aitken", "0.5")
        tol = st.number_input("Tolerancia", value=1e-8, step=1e-8, format="%.10f", key="tol_pfA")
        max_iter = st.number_input("Máximo de iteraciones", value=50, min_value=1, step=1, key="it_pfA")
        if st.button("▶️ Ejecutar", key="btn_run_fixed_aitken"):
            try:
                x0 = eval_scalar(x0_txt)
                g = make_function(expr_g); res = fixed_point_aitken(g, x0, tol=tol, max_iter=max_iter); steps=res.get("steps", [])
                root, msg = res.get("root"), res.get("message","")
                st.info((msg + (f"  |  Aproximación ≈ **{root:.12f}**" if root is not None else "")) or "Listo.")
                if steps:
                    df = pd.DataFrame(steps)
                    st.dataframe(df.style.format({"x":"{:.12f}","g(x)":"{:.12f}",
                                                  "x_nuevo":"{:.12f}","|Δ|":"{:.3e}","x^Aitken":"{:.12f}"}),
                                  use_container_width=True, hide_index=True)
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV", data=csv_buf.getvalue(),
                                       file_name="punto_fijo_aitken.csv", mime="text/csv", key="dl_pfA")
                    def g_np(xx): return make_function(expr_g)(xx)
                    xmn, xmx = (min(xmin, *[s["x"] for s in steps])-0.5,
                                max(xmax, *[s["x"] for s in steps])+0.5) if auto_range and steps else (float(xmin), float(xmax))
                    plot_gx(g_np, xmn, xmx, steps=steps, title="Punto fijo (+ Aitken Δ²: cálculo)")
            except Exception as e: st.error(f"Error: {e}")

    elif method == "Bisección":
        expr_f = text_input_state("expr_root_bis", "f(x) =", "x**3 - x - 4")
        render_keyboard("expr_root_bis", "⌨️ Teclado para f(x)")
        a_txt = scalar_input_with_pi("Extremo a (expresión)", "a_bis", "0")
        b_txt = scalar_input_with_pi("Extremo b (expresión)", "b_bis", "3")
        tol = st.number_input("Tolerancia", value=1e-6, step=1e-6, format="%.10f", key="tol_bis")
        max_iter = st.number_input("Máximo de iteraciones", value=50, min_value=1, step=1, key="it_bis")
        if st.button("▶️ Ejecutar", key="btn_run_bis"):
            try:
                a = eval_scalar(a_txt); b = eval_scalar(b_txt)
                f = make_function(expr_f); res = bisection(f, a, b, tol=tol, max_iter=max_iter); steps=res.get("steps", [])
                root, msg = res.get("root"), res.get("message","")
                st.info((msg + (f"  |  Raíz ≈ **{root:.10f}**" if root is not None else "")) or "Listo.")
                if steps:
                    df = pd.DataFrame(steps)
                    st.dataframe(df.style.format({"a":"{:.6f}","b":"{:.6f}","m":"{:.6f}",
                                                  "f(a)":"{:.6e}","f(b)":"{:.6e}","f(m)":"{:.6e}"}),
                                  use_container_width=True, hide_index=True)
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV", data=csv_buf.getvalue(),
                                       file_name="biseccion.csv", mime="text/csv", key="dl_bis")
                    xmn, xmx = (min(xmin, *[s["m"] for s in steps])-0.5,
                                max(xmax, *[s["m"] for s in steps])+0.5) if auto_range and steps else (float(xmin), float(xmax))
                    plot_fx(f, xmn, xmx, steps=steps, iters_key_x="m", title="Bisección")
            except Exception as e: st.error(f"Error: {e}")

# -------------------------------
# INTEGRACIÓN
# -------------------------------
if modo == "Integración":
    st.markdown("**Reglas de Newton–Cotes, Gauss-Legendre y Monte Carlo (1D y 2D)**")

    metodo_int = st.selectbox("Método de integración", [
        "Trapecio (simple)", "Trapecio (compuesta)",
        "Simpson 1/3 (simple)", "Simpson 1/3 (compuesta)",
        "Simpson 3/8 (simple)", "Simpson 3/8 (compuesta)",
        "Rectángulo medio (compuesta)",
        "Monte Carlo (hit-or-miss)", "Monte Carlo (promedio)",
        "Monte Carlo 2D (promedio)",
        "Gauss-Legendre (referencia)"
    ], key="sel_metodo_int")

    # ======== 2D: sólo f(x,y) ========
    if metodo_int == "Monte Carlo 2D (promedio)":
        f2d_expr = text_input_state("expr_f_int_2d", "f(x,y) =", "x*exp(y)")
        render_keyboard("expr_f_int_2d", "⌨️ Teclado para f(x,y)")

        ax_txt = scalar_input_with_pi("a_x", "ax2d", "0")
        bx_txt = scalar_input_with_pi("b_x", "bx2d", "1")
        ay_txt = scalar_input_with_pi("a_y", "ay2d", "1")
        by_txt = scalar_input_with_pi("b_y", "by2d", "3")

        c1, c2, c3 = st.columns(3)
        with c1: N = st.number_input("N (muestras)", value=10000, min_value=1, step=100, key="N_2d")
        with c2: seed = st.number_input("Semilla", value=0, min_value=0, step=1, key="seed_2d")
        with c3: ci_level = st.number_input("IC (%)", value=95.0, min_value=0.01, max_value=99.9999, step=0.1, key="ci_level_2d")

        if st.button("▶️ Integrar 2D", key="btn_run_int2d"):
            try:
                ax_, bx_ = eval_scalar(ax_txt), eval_scalar(bx_txt)
                ay_, by_ = eval_scalar(ay_txt), eval_scalar(by_txt)
                fxy = make_function_2d(f2d_expr)
                res = mc2d_promedio(fxy, ax_, bx_, ay_, by_, int(N), seed=int(seed))
                p = 0.5 + float(ci_level)/200.0
                z = norm_ppf(p)
                lo, hi = res["xbar"] - z*res["stderr"], res["xbar"] + z*res["stderr"]
                st.success(f"MC 2D: **{res['xbar']:.10f}**  |  σ̂ ≈ {res['std']:.6f}  |  IC{ci_level:.3f}% ≈ [{lo:.10f}, {hi:.10f}]")
                st.markdown(
                    rf"""
**Estadísticos del estimador**  
- $\bar{{x}}$ = **{res['xbar']:.10f}**  
- Varianza = **{res['variance']:.10f}**  
- Desviación estándar = **{res['std']:.10f}**  
- Error estándar = **{res['stderr']:.10f}**  

**(Referencia sobre $f(x,y)$ sin escalar)**  
- $\overline{{f}}$ = {res['f_mean']:.6f}  
- Var(f) = {res['f_var']:.6f} • σ(f) = {res['f_std']:.6f}
""")
            except Exception as e:
                st.error(f"Error: {e}")

    # ======== 1D: f(x) y [a,b] ========
    else:
        expr_f = text_input_state("expr_f_int", "f(x) =", "sin(x)")
        render_keyboard("expr_f_int", "⌨️ Teclado para f(x)")
        a_txt = scalar_input_with_pi("a (límite inferior, expresión)", "a_int", "0")
        b_txt = scalar_input_with_pi("b (límite superior, expresión)", "b_int", PI_NUM)

        n = N = seed = n_gl = None
        ci_level = 95.0
        if "compuesta" in metodo_int:
            n = st.number_input("n (subintervalos)", value=10, min_value=1, step=1, key="n_comp")
        if "Monte Carlo" in metodo_int:
            c1, c2, c3 = st.columns(3)
            with c1: N = st.number_input("N (muestras)", value=5000, min_value=1, step=100, key="N_1d")
            with c2: seed = st.number_input("Semilla (opcional)", value=0, min_value=0, step=1, key="seed_1d")
            with c3: ci_level = st.number_input("IC (%)", value=95.0, min_value=0.01, max_value=99.9999, step=0.1, key="ci_level_1d")
            show_conv = st.checkbox("Mostrar convergencia (1D)", value=True, key="show_conv_1d")
        if "Gauss-Legendre" in metodo_int:
            n_gl = st.number_input("Puntos Gauss-Legendre", value=8, min_value=2, step=1, key="n_gl")

        if st.button("▶️ Integrar", key="btn_run_int"):
            try:
                a = eval_scalar(a_txt); b = eval_scalar(b_txt)
                if a == b: raise ValueError("a y b no pueden ser iguales.")
                f = make_function(expr_f)
                approx = None; sample_points = None; info_extra = []

                if metodo_int == "Trapecio (simple)":
                    approx = trapecio_simple(f, a, b); sample_points = [a, b]

                elif metodo_int == "Trapecio (compuesta)":
                    approx = trapecio_compuesto(f, a, b, int(n)); sample_points = np.linspace(a, b, int(n)+1)

                elif metodo_int == "Simpson 1/3 (simple)":
                    approx = simpson_13_simple(f, a, b); sample_points = [a, 0.5*(a+b), b]

                elif metodo_int == "Simpson 1/3 (compuesta)":
                    approx = simpson_13_compuesto(f, a, b, int(n)); sample_points = np.linspace(a, b, int(n)+1)

                elif metodo_int == "Simpson 3/8 (simple)":
                    approx = simpson_38_simple(f, a, b); h=(b-a)/3.0; sample_points=[a, a+h, a+2*h, b]

                elif metodo_int == "Simpson 3/8 (compuesta)":
                    approx = simpson_38_compuesto(f, a, b, int(n)); sample_points = np.linspace(a, b, int(n)+1)

                elif metodo_int == "Rectángulo medio (compuesta)":
                    approx = rectangulo_medio_compuesto(f, a, b, int(n)); h=(b-a)/int(n); sample_points=np.linspace(a+h/2.0, b-h/2.0, int(n))

                elif metodo_int == "Monte Carlo (hit-or-miss)":
                    res = mc_hit_or_miss(f, a, b, int(N), seed=int(seed) if seed is not None else None)
                    p = 0.5 + float(ci_level)/200.0
                    z = norm_ppf(p)
                    ic_low, ic_high = res["xbar"] - z*res["stderr"], res["xbar"] + z*res["stderr"]
                    st.success(f"MC hit-or-miss: **{res['xbar']:.10f}**  |  σ̂ ≈ {res['std']:.6f}  |  IC{ci_level:.3f}% ≈ [{ic_low:.10f}, {ic_high:.10f}]")
                    st.markdown(
                        f"**Estadísticos** — $\\bar{{x}}$={res['xbar']:.10f} • Var={res['variance']:.10f} • σ={res['std']:.10f} • Error est.={res['stderr']:.10f}"
                    )
                    plot_mc_scatter(res["xs"], res["ys"], res["success"], f, a, b, res["y_min"], res["y_max"], "Monte Carlo (hit-or-miss)")
                    if show_conv:
                        try_ref = gauss_legendre(f, a, b, puntos=8)
                        plot_convergence(res["cum_est"], true_ref=try_ref, title="Convergencia (hit-or-miss)")
                        info_extra.append(("Gauss-Legendre (8 pts, ref)", try_ref))
                    df = pd.DataFrame({"x": res["xs"], "y": res["ys"], "éxito": res["success"].astype(int)})
                    if len(df) > 5000: df = df.sample(5000, random_state=0)
                    st.dataframe(df.head(5000), use_container_width=True)

                elif metodo_int == "Monte Carlo (promedio)":
                    res = mc_promedio(f, a, b, int(N), seed=int(seed) if seed is not None else None)
                    p = 0.5 + float(ci_level)/200.0
                    z = norm_ppf(p)
                    ic_low, ic_high = res["xbar"] - z*res["stderr"], res["xbar"] + z*res["stderr"]
                    st.success(f"MC promedio: **{res['xbar']:.10f}**  |  σ̂ ≈ {res['std']:.6f}  |  IC{ci_level:.3f}% ≈ [{ic_low:.10f}, {ic_high:.10f}]")
                    st.markdown(
                        rf"""
**Estadísticos del estimador** — $\bar{{x}}$={res['xbar']:.10f} • Var={res['variance']:.10f} • σ={res['std']:.10f} • Error est.={res['stderr']:.10f}  
**Sobre $f(x)$ (referencia)** — $\overline{{f}}$={res['fx_mean']:.6f} • Var(f)={res['fx_var']:.6f} • σ(f)={res['fx_std']:.6f}
"""
                    )
                    if show_conv:
                        try_ref = gauss_legendre(f, a, b, puntos=8)
                        plot_convergence(res["cum_est"], true_ref=try_ref, title="Convergencia (promedio)")
                        info_extra.append(("Gauss-Legendre (8 pts, ref)", try_ref))
                    fig, ax = plt.subplots(figsize=(7, 4.2))
                    ax.hist(res["fx"]*(b-a), bins=min(30,max(5,int(N)//5)), edgecolor='black', alpha=0.7)
                    ax.axvline(res["xbar"], linestyle='--', linewidth=1, label='Media estimada')
                    ax.set_title("Distribución muestral de f(x)*(b-a)")
                    ax.set_xlabel("f(x)*(b-a)"); ax.set_ylabel("Frecuencia")
                    ax.grid(True, linestyle="--", linewidth=0.5); ax.legend(); st.pyplot(fig)
                    df = pd.DataFrame({"x": res["xs"], "f(x)": res["fx"]})
                    if len(df) > 5000: df = df.sample(5000, random_state=0)
                    st.dataframe(df.head(5000), use_container_width=True)

                elif metodo_int == "Gauss-Legendre (referencia)":
                    approx = gauss_legendre(f, a, b, puntos=int(n_gl))
                    st.info(f"Gauss-Legendre ({int(n_gl)} pts): **{approx:.10f}**")

                if metodo_int not in ["Monte Carlo (hit-or-miss)", "Monte Carlo (promedio)"]:
                    st.success(f"Resultado aproximado de la integral: **{approx:.10f}**")
                    if sample_points is not None:
                        sp_arr = np.array(sample_points, dtype=float)
                        if sp_arr.ndim == 0: sp_arr = np.array([float(sp_arr)])
                        if len(sp_arr) <= 400:
                            st.dataframe(pd.DataFrame({"x": sp_arr, "f(x)": f(sp_arr)}), use_container_width=True)
                    plot_integrand(f, a, b, n=n, sample_points=sample_points, title=f"Integración: {metodo_int}")

                if info_extra:
                    st.caption("Referencias: " + " • ".join([f"{k}: {v:.10f}" for k, v in info_extra]))

            except Exception as e:
                st.error(f"Error: {e}")

st.caption("Teclado en Raíces e Integración. El botón π inserta 3.141592653589793. "
           "En Monte Carlo reporto media, varianza, desviación y error estándar del **estimador** de la integral. "
           "El IC es editable (por ejemplo 99.7).")
# Ejecutar:  streamlit run numerical_methods_streamlit.py