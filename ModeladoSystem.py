# numerical_methods_streamlit.py
import ast, io, re, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import sympy as sp
from numpy.polynomial.legendre import leggauss

st.set_page_config(page_title="Métodos numéricos: raíces e integración",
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


# ===== Errores de truncamiento (Newton–Cotes) =====
def trunc_error_trap_simple(expr_f, a, b, xi):
    # E_T = -(b-a)^3/12 * f''(xi)
    x = sp.symbols('x')
    f2 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 2)
    f2f = sp.lambdify(x, f2, 'numpy')
    E = -((b - a)**3) / 12.0 * float(f2f(xi))
    return E, f2, float(f2f(xi))

def trunc_error_trap_comp(expr_f, a, b, n, xi):
    # E_comp = -(b-a) h^2 / 12 * f''(xi),  h=(b-a)/n
    x = sp.symbols('x')
    f2 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 2)
    f2f = sp.lambdify(x, f2, 'numpy')
    h = (b - a) / float(n)
    E = -((b - a) * h**2) / 12.0 * float(f2f(xi))
    return E, f2, float(f2f(xi))

def trunc_error_simp13_simple(expr_f, a, b, xi):
    # E_S = -(b-a)^5 / 2880 * f^{(4)}(xi)
    x = sp.symbols('x')
    f4 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 4)
    f4f = sp.lambdify(x, f4, 'numpy')
    E = -((b - a)**5) / 2880.0 * float(f4f(xi))
    return E, f4, float(f4f(xi))

def trunc_error_simp13_comp(expr_f, a, b, n, xi):
    # E_comp = -(b-a) h^4 / 180 * f^{(4)}(xi),  h=(b-a)/n, n par
    x = sp.symbols('x')
    f4 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 4)
    f4f = sp.lambdify(x, f4, 'numpy')
    h = (b - a) / float(n)
    E = -((b - a) * h**4) / 180.0 * float(f4f(xi))
    return E, f4, float(f4f(xi))
# ===== Errores de truncamiento: Simpson 3/8 =====
def trunc_error_simp38_simple(expr_f, a, b, xi):
    """
    Regla simple (3 subintervalos):  h = (b-a)/3
    E = - (b-a) * h^4 / 80 * f^{(4)}(xi)
      = - (b-a)^5 / 6480 * f^{(4)}(xi)
    """
    x = sp.symbols('x')
    f4 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 4)
    f4f = sp.lambdify(x, f4, 'numpy')
    h = (b - a) / 3.0
    E = - (b - a) * (h**4) / 80.0 * float(f4f(xi))
    return E, f4, float(f4f(xi))

def trunc_error_simp38_comp(expr_f, a, b, n, xi):
    """
    Regla compuesta (n múltiplo de 3):  h = (b-a)/n
    E_comp = - (b-a) * h^4 / 80 * f^{(4)}(xi)
    """
    x = sp.symbols('x')
    f4 = sp.diff(sp.sympify(normalize_expr(expr_f)), x, 4)
    f4f = sp.lambdify(x, f4, 'numpy')
    h = (b - a) / float(n)
    E = - (b - a) * (h**4) / 80.0 * float(f4f(xi))
    return E, f4, float(f4f(xi))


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
# Métodos de integración de EDO (Euler, Heun, RK4)
# ==============================
def euler_step(f, x, y, h):
    return y + h * f(x, y)

def heun_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h, y + h * k1)
    return y + (h/2.0) * (k1 + k2)

def rk4_step_only(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h/2, y + h*k1/2)
    k3 = f(x + h/2, y + h*k2/2)
    k4 = f(x + h,   y + h*k3)
    return y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)  # ⬅️ SOLO y_next (float)

def rk4_step_details(f, x, y, h):
    k1 = float(f(x, y))
    k2 = float(f(x + h/2, y + h*k1/2))
    k3 = float(f(x + h/2, y + h*k2/2))
    k4 = float(f(x + h,   y + h*k3))
    y_next = y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    return k1, k2, k3, k4, y_next  # ⬅️ para tu tablita de las dos primeras iteraciones

# --- RK4 con tabla de k's (guarda todas o solo las primeras N filas) ---
def rk4_fixed_details(f, x0, y0, xf, h, save_all=False, first_rows=2):
    n  = int(np.round((xf - x0)/h))
    xs = x0 + h*np.arange(n+1, dtype=float)
    xs[-1] = float(xf)
    ys = np.empty(n+1, dtype=float)
    ys[0] = float(y0)

    rows = []
    for i in range(n):
        x, y = xs[i], ys[i]
        k1 = float(f(x, y))
        k2 = float(f(x + h/2.0, y + h*k1/2.0))
        k3 = float(f(x + h/2.0, y + h*k2/2.0))
        k4 = float(f(x + h,     y + h*k3))
        y_next = y + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        ys[i+1] = y_next

        if save_all or i < first_rows:
            rows.append({
                "iter": i+1, "x_n": x, "y_n": y,
                "k1": k1, "k2": k2, "k3": k3, "k4": k4,
                "y_{n+1}": y_next
            })

    return xs, ys, rows


_STEPS = {
    "euler": euler_step,
    "heun": heun_step,
    "rk4": rk4_step_only,
}

def analytic_solution_if_ygx(expr_f, x0, y0):
        import sympy as sp
        x, y = sp.symbols('x y')
        loc = {'sin': sp.sin, 'cos': sp.cos, 'exp': sp.exp, 'ln': sp.log, 'sqrt': sp.sqrt, 'pi': sp.pi}
        try:
            f_sym = sp.sympify(expr_f, locals=loc)
            g = sp.simplify(f_sym / y)
            if g.free_symbols <= {x}:  # depende solo de x
                G = sp.integrate(g, x)
                G = sp.lambdify(x, G, 'numpy')
                def y_exact(xx):
                    return float(y0) * np.exp(G(xx) - G(x0))
                return y_exact
        except Exception:
            pass
        return None
def solve_ivp_fixed(f, x0, y0, xf, h, method="euler"):
    import numpy as np
    n  = int(np.round((xf - x0)/h))
    xs = x0 + h*np.arange(n+1, dtype=float)
    xs[-1] = float(xf)
    ys = np.empty(n+1, dtype=float)
    ys[0] = float(y0)

    for i in range(n):
        x, y = xs[i], ys[i]
        if method == "euler":
            y1 = y + h*float(f(x, y))
        elif method == "heun":
            k1 = float(f(x, y))
            ypred = y + h*k1
            k2 = float(f(x + h, ypred))
            y1 = y + (h/2.0)*(k1 + k2)
        elif method == "rk4":
            k1 = float(f(x, y))
            k2 = float(f(x + h/2.0, y + h*k1/2.0))
            k3 = float(f(x + h/2.0, y + h*k2/2.0))
            k4 = float(f(x + h,     y + h*k3))
            y1 = y + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        else:
            raise ValueError(f"Método no soportado: {method}")
        ys[i+1] = y1

    return xs, ys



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

def fixed_point_aitken(g, x0, tol=1e-6, max_iter=50, eps_denom=1e-14):
    steps = []
    x = float(x0)
    for i in range(1, int(max_iter) + 1):
        # Paso de punto fijo
        x1 = g(x)
        if not np.isfinite(x1):
            return {"converged": False, "message": "g(x) no es finito.", "steps": steps}

        # Segundo paso para Aitken
        x2 = g(x1)
        xA = None
        if np.isfinite(x2):
            denom = (x2 - 2.0 * x1 + x)
            if abs(denom) > eps_denom:
                xA = x - ((x1 - x) ** 2) / denom  # Aitken Δ²

        # Elegimos siguiente x: acelerado si está disponible; si no, PF normal
        next_x = xA if (xA is not None and np.isfinite(xA)) else x1
        err = abs(next_x - x)

        steps.append({
            "Iteración": i,
            "x": x,
            "g(x)": x1,
            "x_nuevo": next_x,   # lo que realmente usamos para la siguiente iteración
            "|Δ|": err,          # error medido con el valor usado
            "x^Aitken": xA       # sólo informativo; puede ser None
        })

        if err < tol:
            accel = " (Aitken/Steffensen)" if (xA is not None and np.isfinite(xA)) else " (sin acelerar)"
            return {
                "converged": True,
                "root": next_x,
                "steps": steps,
                "message": f"Punto fijo{accel} convergió en {i} iteraciones."
            }

        x = next_x  # ¡iteramos con el acelerado si se pudo!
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

def eval_with_limits_on_nodes(expr_f: str, f_num, xs, a, b):
    x = sp.Symbol('x')
    # admite 'ln', 'exp', 'sqrt', 'pi' como en tu UI
    locals_map = {'ln': sp.log, 'exp': sp.exp, 'sqrt': sp.sqrt, 'pi': sp.pi}
    f_sym = None
    if expr_f.strip():
        try:
            f_sym = sp.sympify(expr_f, locals=locals_map)
        except Exception:
            f_sym = None

    fxs, replaced = [], []
    for xi in xs:
        val = f_num(float(xi))
        if np.isfinite(val):
            fxs.append(float(val))
            replaced.append(False)
            continue

        # Si dio NaN/Inf intentamos límite (dos lados) y, si falla, lado apropiado
        lim_val = None
        if f_sym is not None:
            try:
                L = sp.limit(f_sym, x, xi)  # límite bilateral
                if L.is_finite:
                    lim_val = float(L.evalf())
                else:
                    # extremo izquierdo/derecho si corresponde
                    if np.isclose(xi, a):
                        L = sp.limit(f_sym, x, xi, dir='+')
                    elif np.isclose(xi, b):
                        L = sp.limit(f_sym, x, xi, dir='-')
                    if L.is_finite:
                        lim_val = float(L.evalf())
            except Exception:
                lim_val = None

        # último recurso: pequeña perturbación (evita romper el flujo)
        if lim_val is None:
            eps = 1e-10
            probe = xi + (eps if np.isclose(xi, a) else (-eps if np.isclose(xi, b) else eps))
            lim_val = float(f_num(float(probe)))

        fxs.append(lim_val)
        replaced.append(True)

    return np.array(fxs, dtype=float), replaced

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
# Interpolación de Lagrange (polinomio + error local/global)
# ==============================

def lagrange_basis_polys(xs: np.ndarray):
    """
    Devuelve la lista de polinomios de base de Lagrange L_i(x) en forma de coeficientes (numpy.poly1d).
    Cada L_i(x) = ∏_{j≠i} (x - x_j)/(x_i - x_j).
    """
    n = len(xs) - 1
    L_list = []
    for i in range(n+1):
        # Numerador: polinomio con raíces en {x_j: j != i}
        roots = np.delete(xs, i)
        num = np.poly(roots)  # coeficientes del polinomio ∏(x - roots[j])
        denom = np.prod(xs[i] - roots, dtype=float)
        L_i = np.poly1d(num / denom)
        L_list.append(L_i)
    return L_list  # lista de poly1d

def lagrange_interpolant(xs: np.ndarray, ys: np.ndarray):
    """
    Devuelve:
      - P(x) como función evaluable (vectorizada),
      - polyP como numpy.poly1d (coeficientes),
      - lista de L_i(x) (poly1d).
    """
    L_list = lagrange_basis_polys(xs)
    polyP = np.poly1d([0.0])
    for i, L_i in enumerate(L_list):
        polyP = polyP + ys[i] * L_i

    def P(x):
        return np.polyval(polyP, x)
    return P, polyP, L_list

def omega_product(xs: np.ndarray, x):
    """ω(x) = ∏(x - x_i). Soporta x escalar o array."""
    x = np.asarray(x)
    w = np.ones_like(x, dtype=float)
    for xi in xs:
        w = w * (x - xi)
    return w

def max_abs_on_interval(func, a: float, b: float, samples: int = 4001):
    """Máximo aproximado de |func| en [a,b] por muestreo denso."""
    grid = np.linspace(a, b, samples)
    vals = np.nan_to_num(func(grid), nan=0.0, posinf=np.inf, neginf=-np.inf)
    return float(np.max(np.abs(vals)))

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
st.title("Métodos numéricos: raíces e integración")

modo = st.selectbox("Elegí el tipo de problema", ["Raíces", "Integración", "Interpolación (Lagrange)","Integrales simbólicas","EDO (Euler/RK4)"], key="sel_modo")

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
        
        xi_err_txt = scalar_input_with_pi("ξ para error teórico (truncamiento)", "xi_err", "0.5")

        if st.button("▶️ Integrar", key="btn_run_int"):
            try:
                a = eval_scalar(a_txt); b = eval_scalar(b_txt)
                if a == b: raise ValueError("a y b no pueden ser iguales.")
                f = make_function(expr_f)
                approx = None; sample_points = None; info_extra = []

                if metodo_int == "Trapecio (simple)":
                    approx = trapecio_simple(f, a, b); sample_points = [a, b]
                    if expr_f.strip():
                        xi_err = eval_scalar(xi_err_txt)
                        E, f2_expr, f2_xi = trunc_error_trap_simple(expr_f, a, b, xi_err)
                        st.caption(f"Error de truncamiento (Trapecio simple):  E_T = -((b-a)^3/12) f''(ξ)")
                        st.info(f"Con ξ={xi_err:.6g}:  f''(ξ)≈{f2_xi:.6g}  →  E_T≈{E:.6g}")

                elif metodo_int == "Trapecio (compuesta)":
                    n_int = int(n)
                    xs = np.linspace(a, b, n_int + 1)

                    # valores de f en nodos, con L'Hôpital cuando haga falta
                    fxs, replaced = eval_with_limits_on_nodes(expr_f, f, xs, a, b)

                    # trapecio compuesto con esos valores (evita NaN)
                    h = (b - a) / n_int
                    approx = h * (0.5*(fxs[0] + fxs[-1]) + fxs[1:-1].sum())

                    # áreas por subintervalo y acumulada (para la tabla)
                    areas = 0.5 * h * (fxs[:-1] + fxs[1:])
                    areas_cum = np.cumsum(areas)

                    rows = []
                    for i in range(n_int):
                        rows.append({
                            "i": i + 1,
                            "x_i": xs[i],
                            "x_{i+1}": xs[i+1],
                            "f(x_i)": fxs[i],
                            "f(x_{i+1})": fxs[i+1],
                            "Área_i": areas[i],
                            "Área acumulada": areas_cum[i],
                            "L'Hôpital en x_i": "sí" if replaced[i] else "no",
                        })
                    df = pd.DataFrame(rows)

                    st.success(f"Resultado aproximado de la integral: {approx:.12f}")
                    st.dataframe(
                        df.style.format({
                            "x_i": "{:.6f}", "x_{i+1}": "{:.6f}",
                            "f(x_i)": "{:.6f}", "f(x_{i+1})": "{:.6f}",
                            "Área_i": "{:.9f}", "Área acumulada": "{:.9f}"
                        }),
                        use_container_width=True, hide_index=True
                    )
                    csv_buf = io.StringIO(); df.to_csv(csv_buf, index=False)
                    st.download_button("⬇️ CSV (trapecios)", data=csv_buf.getvalue(),
                                    file_name="trapecio_compuesto_detalle.csv", mime="text/csv")

                    # Fórmulas (como ya tenías) + nota de extensión por continuidad
                    if expr_f.strip():
                        xi_err = eval_scalar(xi_err_txt)
                        E, f2_expr, f2_xi = trunc_error_trap_comp(expr_f, a, b, n_int, xi_err)
                        st.caption(r"**Nodos y paso:**  $h=\frac{b-a}{n}$,  $x_i=a+i\,h$  para  $i=0,\dots,n$.")
                        st.caption(r"**Trapecio compuesta:**  $T_n=h\!\left[\frac{f(a)+f(b)}{2}+\sum_{i=1}^{n-1} f(x_i)\right]"
                                r"\;=\;\sum_{i=0}^{n-1}\frac{h}{2}\,[\,f(x_i)+f(x_{i+1})\,]$.")
                        st.caption(r"**Extensión por continuidad (L'Hôpital):** "
                                r"si $f$ no es finita en un nodo $x_0$ pero $\lim_{x\to x_0} f(x)$ existe, "
                                r"se usa ese límite. Ej.: $\lim_{x\to 0}\frac{\ln(1+x)}{x} = "
                                r"\lim \frac{(1/(1+x))}{1}=1$.")
                        st.caption(r"**Error de truncamiento:**  $E_{\mathrm{comp}}=I-T_n=-\frac{(b-a)}{12}\,h^2\,f''(\xi)$,  "
                                r"con orden  $\mathcal{O}(h^2)$.")
                        st.info(f"Con n={n_int}, ξ={xi_err:.6g}:  f''(ξ)≈{f2_xi:.6g}  →  E_comp≈{E:.6g}")

                elif metodo_int == "Simpson 1/3 (simple)":
                    approx = simpson_13_simple(f, a, b); sample_points = [a, 0.5*(a+b), b]
                    if expr_f.strip():
                        xi_err = eval_scalar(xi_err_txt)
                        E, f4_expr, f4_xi = trunc_error_simp13_comp(expr_f, a, b, int(n), xi_err)
                        st.caption(r"Error de truncamiento (Simpson 1/3 compuesta):  $E_{comp}= -\frac{(b-a)h^4}{180}\,f^{(4)}(\xi)$,  $h=\frac{b-a}{n}$ (n par)")
                        st.info(f"Con n={int(n)}, ξ={xi_err:.6g}:  f⁽⁴⁾(ξ)≈{f4_xi:.6g}  →  E_comp≈{E:.6g}")

                elif metodo_int == "Simpson 1/3 (compuesta)":
                    n_int = int(n)
                    if n_int % 2 != 0:
                        st.error("Simpson 1/3 compuesta requiere n par.")
                    else:
                        xs = np.linspace(a, b, n_int + 1)

                        # f(x_i) con límite si hace falta
                        fxs, replaced = eval_with_limits_on_nodes(expr_f, f, xs, a, b)

                        h = (b - a) / n_int

                        # fórmula compuesta: pesos 1,4,2,4,2,...,4,1
                        weights = np.ones(n_int + 1)
                        weights[1:-1:2] = 4
                        weights[2:-1:2] = 2
                        approx = (h / 3.0) * np.sum(weights * fxs)

                        # áreas por "panel" (usa 3 puntos) y acumulada
                        panels, areas, areas_cum = [], [], []
                        acc = 0.0
                        for i in range(0, n_int, 2):
                            Ai = (h / 3.0) * (fxs[i] + 4*fxs[i+1] + fxs[i+2])
                            acc += Ai
                            areas.append(Ai); areas_cum.append(acc)
                            panels.append({
                                "panel": i//2 + 1,
                                "x_0": xs[i],     "f(x_0)": fxs[i],
                                "x_1": xs[i+1],   "f(x_1)": fxs[i+1],
                                "x_2": xs[i+2],   "f(x_2)": fxs[i+2],
                                "Área_panel": Ai, "Acumulada": acc,
                                "L'Hôpital": "sí" if (replaced[i] or replaced[i+1] or replaced[i+2]) else "no"
                            })
                        df = pd.DataFrame(panels)

                        st.success(f"Resultado aproximado de la integral: {approx:.12f}")
                        st.dataframe(
                            df.style.format({
                                "x_0":"{:.6f}","x_1":"{:.6f}","x_2":"{:.6f}",
                                "f(x_0)":"{:.6f}","f(x_1)":"{:.6f}","f(x_2)":"{:.6f}",
                                "Área_panel":"{:.9f}","Acumulada":"{:.9f}"
                            }), use_container_width=True, hide_index=True
                        )

                        # Fórmulas + error (manteniendo tu bloque existente)
                        if expr_f.strip():
                            xi_err = eval_scalar(xi_err_txt)
                            E, f4_expr, f4_xi = trunc_error_simp13_comp(expr_f, a, b, n_int, xi_err)
                            st.caption(r"**Simpson 1/3 (compuesta, n par):**  "
                                    r"$S_{1/3}^{(n)}=\frac{h}{3}\!\left(f(x_0)+f(x_n)+4\!\!\sum_{\substack{1\le i\le n-1\\ i\ \text{impar}}}\! f(x_i)"
                                    r"+2\!\!\sum_{\substack{2\le i\le n-2\\ i\ \text{par}}}\! f(x_i)\right)$,  $h=\frac{b-a}{n}$.")
                            st.caption(r"**Panel:**  $A_i=\frac{h}{3}\,[\,f(x_{2i})+4f(x_{2i+1})+f(x_{2i+2})\,]$.")
                            st.caption(r"**Extensión por continuidad (L'Hôpital):** si $f$ no es finita en un nodo $x_0$ y "
                                    r"$\lim_{x\to x_0} f(x)$ existe, se usa ese límite. Ej.: "
                                    r"$\lim_{x\to 0}\frac{\ln(1+x)}{x}=\lim \frac{(1/(1+x))}{1}=1$.")
                            st.caption(r"**Error (compuesta):**  $E_{\mathrm{comp}}=I-S_{1/3}^{(n)}=-\frac{(b-a)}{180}\,h^4\,f^{(4)}(\xi)$.")
                    st.info(f"Con n={n_int}, ξ={xi_err:.6g}:  f⁽⁴⁾(ξ)≈{f4_xi:.6g}  →  E_comp≈{E:.6g}")



                elif metodo_int == "Simpson 3/8 (simple)":
                    approx = simpson_38_simple(f, a, b); h=(b-a)/3.0; sample_points=[a, a+h, a+2*h, b]
                    if expr_f.strip():
                        xi_err = eval_scalar(xi_err_txt)
                        E, f4_expr, f4_xi = trunc_error_simp38_simple(expr_f, a, b, xi_err)
                        st.caption(r"Error de truncamiento (Simpson 3/8 simple):  $E= -\frac{(b-a)h^4}{80}\,f^{(4)}(\xi)$,  $h=\frac{b-a}{3}$")
                        st.info(f"Con ξ={xi_err:.6g}:  f⁽⁴⁾(ξ)≈{f4_xi:.6g}  →  E≈{E:.6g}")


                elif metodo_int == "Simpson 3/8 (compuesta)":
                    n_int = int(n)
                    if n_int % 3 != 0:
                        st.error("Simpson 3/8 compuesta requiere n múltiplo de 3.")
                    else:
                        xs = np.linspace(a, b, n_int + 1)

                        # f(x_i) con límite si hace falta
                        fxs, replaced = eval_with_limits_on_nodes(expr_f, f, xs, a, b)

                        h = (b - a) / n_int

                        # fórmula compuesta 3/8:
                        # pesos 1,3,3,2,3,3,2,...,3,3,1 (2 en índices múltiples de 3, excepto extremos)
                        weights = np.ones(n_int + 1)
                        for i in range(1, n_int):
                            weights[i] = 2 if (i % 3 == 0) else 3
                        approx = (3*h/8.0) * np.sum(weights * fxs)

                        # áreas por "panel" (usa 4 puntos) y acumulada
                        panels, areas, areas_cum = [], [], []
                        acc = 0.0
                        for j in range(0, n_int, 3):
                            Aj = (3*h/8.0) * (fxs[j] + 3*fxs[j+1] + 3*fxs[j+2] + fxs[j+3])
                            acc += Aj
                            areas.append(Aj); areas_cum.append(acc)
                            panels.append({
                                "panel": j//3 + 1,
                                "x_0": xs[j],     "f(x_0)": fxs[j],
                                "x_1": xs[j+1],   "f(x_1)": fxs[j+1],
                                "x_2": xs[j+2],   "f(x_2)": fxs[j+2],
                                "x_3": xs[j+3],   "f(x_3)": fxs[j+3],
                                "Área_panel": Aj, "Acumulada": acc,
                                "L'Hôpital": "sí" if (replaced[j] or replaced[j+1] or replaced[j+2] or replaced[j+3]) else "no"
                            })
                        df = pd.DataFrame(panels)

                        st.success(f"Resultado aproximado de la integral: {approx:.12f}")
                        st.dataframe(
                            df.style.format({
                                "x_0":"{:.6f}","x_1":"{:.6f}","x_2":"{:.6f}","x_3":"{:.6f}",
                                "f(x_0)":"{:.6f}","f(x_1)":"{:.6f}","f(x_2)":"{:.6f}","f(x_3)":"{:.6f}",
                                "Área_panel":"{:.9f}","Acumulada":"{:.9f}"
                            }), use_container_width=True, hide_index=True
                        )

                        # Fórmulas + error (manteniendo tu bloque existente)
                        if expr_f.strip():
                            xi_err = eval_scalar(xi_err_txt)
                            E, f4_expr, f4_xi = trunc_error_simp38_comp(expr_f, a, b, n_int, xi_err)
                            st.caption(r"**Simpson 3/8 (compuesta, n múltiplo de 3):**  "
                                    r"$S_{3/8}^{(n)}=\frac{3h}{8}\!\left(f(x_0)+f(x_n)"
                                    r"+3\!\!\sum_{\substack{1\le i\le n-1\\ i\not\equiv 0\ (\mathrm{mod}\ 3)}}\! f(x_i)"
                                    r"+2\!\!\sum_{\substack{3\le i\le n-3\\ i\equiv 0\ (\mathrm{mod}\ 3)}}\! f(x_i)\right)$,  $h=\frac{b-a}{n}$.")
                            st.caption(r"**Panel:**  $A_j=\frac{3h}{8}\,[\,f(x_{3j})+3f(x_{3j+1})+3f(x_{3j+2})+f(x_{3j+3})\,]$.")
                            st.caption(r"**Extensión por continuidad (L'Hôpital):** si un nodo da $0/0$ o $\pm\infty$ pero "
                                    r"el límite existe, se usa ese valor (ej.: $\lim_{x\to 0}\frac{\ln(1+x)}{x}=1$).")
                            st.caption(r"**Error (compuesta):**  $E_{\mathrm{comp}}=I-S_{3/8}^{(n)}=-\frac{(b-a)}{80}\,h^4\,f^{(4)}(\xi)$.")
                            st.info(f"Con n={n_int}, ξ={xi_err:.6g}:  f⁽⁴⁾(ξ)≈{f4_xi:.6g}  →  E_comp≈{E:.6g}")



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

if modo == "EDO (Euler/RK4)":
    st.markdown("**Resolución de EDOs con métodos de paso fijo (Euler, Heun, RK4)**")

    expr_f = text_input_state("expr_f_edo", "f(x,y) =", "y")  # EDO: dy/dx = f(x,y)
    render_keyboard("expr_f_edo", "⌨️ Teclado para f(x,y)")

    x0_txt = scalar_input_with_pi("x₀ (condición inicial)", "x0_edo", "0")
    y0_txt = scalar_input_with_pi("y₀ (condición inicial)", "y0_edo", "1")
    xf_txt = scalar_input_with_pi("x final", "xf_edo", "2")
    h = st.number_input("Paso h", value=0.1, step=0.1, format="%.3f", key="h_edo")
    metodo = st.selectbox("Método", ["euler", "heun", "rk4"], key="metodo_edo")
    refine_tol = st.checkbox("Refinar con RK4 hasta max |error| < 1e-6 (parte b)")

    if st.button("▶️ Resolver EDO", key="btn_run_edo"):
        try:
            f = make_function_2d(expr_f)
            x0, y0, xf = eval_scalar(x0_txt), eval_scalar(y0_txt), eval_scalar(xf_txt)

            show_ks = (metodo == "rk4")  # mostramos k's solo en rk4

            if metodo == "rk4":
                xs, ys, k_rows = rk4_fixed_details(f, x0, y0, xf, h, save_all=False, first_rows=2)
            else:
                xs, ys = solve_ivp_fixed(f, x0, y0, xf, h, method=metodo)
                k_rows = []  # no hay k's para euler/heun

            xs = np.asarray(xs, float).reshape(-1)
            ys = np.asarray(ys, float).reshape(-1)

            # exacta (si aplica) y tabla principal
            y_exact_fn = analytic_solution_if_ygx(expr_f, x0, y0)  # opcional
            if y_exact_fn is not None:
                y_exact_vals = np.array([y_exact_fn(xi) for xi in xs], float)
                err = np.abs(ys - y_exact_vals)
                df = pd.DataFrame({"x": xs, "y": ys, "y_exact": y_exact_vals, "|error|": err})
            else:
                df = pd.DataFrame({"x": xs, "y": ys})

            fmt_main = {c: "{:.10f}" for c in df.columns if np.issubdtype(df[c].dtype, np.number)}
            st.dataframe(df.style.format(fmt_main), use_container_width=True, hide_index=True)

            # 🔎 Tabla de k's (primeras 2 iteraciones, como pide el enunciado)
            if show_ks and k_rows:
                dfk = pd.DataFrame(k_rows)
                fmt_k = {"x_n":"{:.6f}","y_n":"{:.10f}","k1":"{:.9f}","k2":"{:.9f}",
                        "k3":"{:.9f}","k4":"{:.9f}","y_{n+1}":"{:.10f}"}
                st.caption("**RK4 – primeras iteraciones (k₁, k₂, k₃, k₄):**")
                st.dataframe(dfk.style.format(fmt_k), use_container_width=True, hide_index=True)

            # gráfico
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.plot(xs, ys, marker="o", label=f"Numérico ({metodo}, h={h:.4f})")
            if y_exact_fn is not None:
                xs_fino = np.linspace(x0, xf, 400)
                ax.plot(xs_fino, [y_exact_fn(xx) for xx in xs_fino], label="Exacta")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(True, linestyle="--", linewidth=0.5); ax.legend()
            st.pyplot(fig)

            # fórmulas (bonito para el informe)
            st.caption(r"**RK4:** $k_1=f(x_n,y_n),\ k_2=f(x_n+\tfrac h2,y_n+\tfrac h2k_1),\ "
                    r"k_3=f(x_n+\tfrac h2,y_n+\tfrac h2k_2),\ k_4=f(x_n+h,y_n+hk_3)$;  "
                    r"$y_{n+1}=y_n+\tfrac h6(k_1+2k_2+2k_3+k_4)$.")
            st.caption(r"**Euler:** $y_{n+1}=y_n+h\,f(x_n,y_n)$;  **Heun:** $y_{n+1}=y_n+\tfrac h2(k_1+k_2)$.")
        except Exception as e:
            st.error(f"Error: {e}")


if modo == "Integrales simbólicas":
    expr_txt = text_input_state("expr_integral", "Expresión f(x,y) =", "2**(x-y)")
    render_keyboard("expr_integral", "⌨️ Teclado para f(x,y)")
    var = st.selectbox("Variable a integrar", ["x", "y"])
    a_txt = scalar_input_with_pi("a (límite inferior, vacío si indefinida)", "a_int_sym", "")
    b_txt = scalar_input_with_pi("b (límite superior, vacío si indefinida)", "b_int_sym", "")

    if st.button("▶️ Integrar simbólicamente"):
        try:
            x, y = sp.symbols('x y')
            f_expr = sp.sympify(normalize_expr(expr_txt))
            a = eval_scalar(a_txt) if a_txt.strip() else None
            b = eval_scalar(b_txt) if b_txt.strip() else None

            if a is not None and b is not None:
                res = sp.integrate(f_expr, (sp.symbols(var), a, b))
            else:
                res = sp.integrate(f_expr, sp.symbols(var))

            st.latex(f"\\int {sp.latex(f_expr)} \\, d{var} = {sp.latex(res)}")
            st.info(f"Valor numérico: {float(res):.10f}" if res.is_number else "Resultado simbólico")
        except Exception as e:
            st.error(f"Error: {e}")

if modo == "Interpolación (Lagrange)":
    st.markdown("**Polinomio interpolante de Lagrange + error local y cota global**")

    # Expresión de f(x) (opcional, para errores exactos y derivadas)
    expr_f = text_input_state("expr_f_interp", "f(x) (opcional, p.ej. log(x+1)) =", "log(x+1)")
    render_keyboard("expr_f_interp", "⌨️ Teclado para f(x)")

    # Nodos y punto de evaluación
    nodos_txt = st.text_input("Nodos x_i (separados por coma)", value="0, 1, 2", key="nodes_lagrange")
    valores_txt = st.text_input("Valores f(x_i) (vacío para usar f(x))", value="", key="vals_lagrange")
    xi_txt = scalar_input_with_pi("Punto ξ para error local (expresión)", "xi_lagrange", "0.45")

    # Intervalo para cota global (por defecto: min/max de nodos)
    a_txt = st.text_input("a (límite inferior para cota global)", value="", key="a_lagrange")
    b_txt = st.text_input("b (límite superior para cota global)", value="", key="b_lagrange")
    m_samples = st.number_input("Muestras para máximos (denso)", value=4001, min_value=401, step=200, key="samples_lagrange")
    xstar_txt = scalar_input_with_pi("x* para derivada (expresión)", "xstar_cdiff", "1.5")
    h_txt = st.text_input("h (opcional; si se deja vacío y el mallado es uniforme se usa Δ/2)",
                        value="", key="h_cdiff")
    
    if st.button("▶️ Construir P(x) y calcular errores", key="btn_run_lagrange"):
        try:
            # Parseo nodos
            xs = np.array([eval_scalar(s) for s in nodos_txt.split(",")], dtype=float)
            if xs.size < 2:
                raise ValueError("Se requieren al menos 2 nodos.")
            # Sort estable (recomendado)
            xs = np.sort(xs)

            # f(x) si está definida
            f = None
            if expr_f.strip():
                f = make_function(expr_f)

            # Valores en nodos
            if valores_txt.strip():
                ys = np.array([eval_scalar(s) for s in valores_txt.split(",")], dtype=float)
                if len(ys) != len(xs):
                    raise ValueError("La cantidad de f(x_i) debe coincidir con la cantidad de nodos.")
            else:
                if f is None:
                    raise ValueError("Sin f(x) ni valores f(x_i). Proveé alguno de los dos.")
                ys = f(xs)



            # Polinomio interpolante
            P, polyP, L_list = lagrange_interpolant(xs, ys)

            # Mostrar coeficientes de P(x)
            st.subheader("Polinomio interpolante")
            coef = polyP.coeffs  # mayor → menor grado
            deg = len(coef) - 1
            st.latex(r"P_n(x)=\sum_{k=0}^{n} a_k x^{\,n-k}")
            st.write(f"Grado n = {deg}")

            df_coef = pd.DataFrame({
                "potencia": [f"x^{deg-k}" for k in range(deg+1)],
                "a_k": [float(c) for c in coef]
            })
            st.dataframe(df_coef, use_container_width=True, hide_index=True)

            # Evaluación puntual y error local (si hay f)
            xi = eval_scalar(xi_txt)
            Px_xi = float(P(xi))
            st.info(f"P(ξ) con ξ={xi:.6f}: **{Px_xi:.10f}**")

            if f is not None:
                fx_xi = float(f(xi))
                err_local = fx_xi - Px_xi
                st.success(f"Error local exacto:  f(ξ) - P(ξ) = **{err_local:.10f}**")

            # Cotas (local y global) usando derivada de orden n+1 vía SymPy si hay expr
            a = eval_scalar(a_txt) if a_txt.strip() else float(xs.min())
            b = eval_scalar(b_txt) if b_txt.strip() else float(xs.max())
            if a > b:
                a, b = b, a

            # ω(x) = ∏(x - x_i)
            omega_xi = float(np.prod([xi - xi_i for xi_i in xs]))
            # Para cota local necesitamos max|f^{(n+1)}| en [a,b]
            local_bound = None
            global_bound = None

            if expr_f.strip():
                # Derivada de orden n+1 con SymPy
                x_sym = sp.symbols('x')
                f_expr = sp.sympify(normalize_expr(expr_f))
                n = len(xs) - 1
                f_n1_expr = sp.diff(f_expr, x_sym, n+1)
                f_n1 = sp.lambdify(x_sym, f_n1_expr, 'numpy')

                # Máximo aproximado de |f^{(n+1)}| en [a,b]
                def dfunc_abs(xx):
                    return np.abs(np.nan_to_num(f_n1(xx)))
                max_dn1 = max_abs_on_interval(dfunc_abs, a, b, samples=int(m_samples))

                # Cota local en ξ
                local_bound = (max_dn1 / math.factorial(n+1)) * abs(omega_xi)

                # Cota global: max|ω(x)| en [a,b]
                def omega_abs(xx):
                    return np.abs(omega_product(xs, xx))
                max_omega = max_abs_on_interval(omega_abs, a, b, samples=int(m_samples))
                global_bound = (max_dn1 / math.factorial(n+1)) * max_omega

                st.subheader("Cotas de error (teóricas por muestreo)")
                st.write(f"Orden del resto: n+1 = {n+1}")
                st.write(f"max |f^{n+1}(x)| en [{a:.6g}, {b:.6g}] ≈ {max_dn1:.6g}")
                st.write(f"|ω(ξ)| = |∏(ξ - x_i)| ≈ {abs(omega_xi):.6g}")
                st.info(f"Cota **local** en ξ:  ≤ {local_bound:.10f}")
                st.info(f"Cota **global** en [{a:.6g}, {b:.6g}]:  ≤ {global_bound:.10f}")
            else:
                st.warning("Para calcular cotas (local/global) necesito f(x) como expresión para derivar (n+1).")
            
            # ===== Derivada por diferencias finitas centrales (punto b) =====
            st.subheader("Derivada por diferencias finitas centrales (punto b)")
            try:
                xstar = eval_scalar(xstar_txt)

                # intentamos detectar mallado uniforme
                diffs = np.diff(xs)
                uniform = np.allclose(diffs, diffs[0], rtol=1e-10, atol=1e-12)
                h = None
                if h_txt.strip():
                    h = eval_scalar(h_txt)
                elif uniform:
                    # si x* es punto medio entre dos nodos, usar h = Δ/2
                    Delta = float(diffs[0])
                    mids = (xs[:-1] + xs[1:]) / 2.0
                    idx = np.where(np.isclose(mids, xstar, rtol=1e-10, atol=1e-12))[0]
                    if idx.size > 0:
                        h = Delta / 2.0

                if h is not None:
                    # Caso general: evaluamos P en x*±h (si no hay f(x) tabulada en esos puntos)
                    left, right = xstar - h, xstar + h

                    # Si justo caen en nodos, usar los valores de la tabla; si no, usar P
                    def val_at(xq):
                        # ¿coincide con un nodo?
                        j = np.where(np.isclose(xs, xq, rtol=1e-10, atol=1e-12))[0]
                        if j.size > 0:
                            return float(ys[j[0]])
                        return float(P(xq))

                    f_plus = val_at(right)
                    f_minus = val_at(left)
                    deriv_central = (f_plus - f_minus) / (2.0 * h)
                    st.info(f"f'(x*) ≈ [f(x*+h) - f(x*-h)]/(2h) con x*={xstar:g}, h={h:g}  →  **{deriv_central:.10f}**")

                    # Si tenés f(x), mostramos el valor “real” y el error
                    if f is not None:
                        # derivada real vía SymPy si está disponible
                        x_sym = sp.symbols('x')
                        f_expr = sp.sympify(normalize_expr(expr_f))
                        f1_expr = sp.diff(f_expr, x_sym, 1)
                        f1 = sp.lambdify(x_sym, f1_expr, 'numpy')
                        real = float(f1(xstar))
                        st.caption(f"Valor de referencia con f'(x): {real:.10f}  |  Error ≈ {abs(real-deriv_central):.3e}")
                else:
                    st.warning("No se pudo inferir h automáticamente. Ingresá un h (por ejemplo, si los nodos son 0,1,2 y x*=1.5, usá h=0.5).")

            except Exception as e:
                st.error(f"Error en derivada central: {e}")
           


            # Gráficos: f(x) vs P(x)
            st.subheader("Gráfico f(x) y P(x)")
            xmin_plot = min(a, xs.min())
            xmax_plot = max(b, xs.max())
            grid = np.linspace(xmin_plot, xmax_plot, 600)
            fig, ax = plt.subplots(figsize=(7, 4.2))
            if f is not None:
                ax.plot(grid, f(grid), label="f(x)")
            ax.plot(grid, P(grid), "--", label=f"P_{deg}(x)")
            ax.scatter(xs, ys, s=40, label="Nodos (x_i, f(x_i))")
            ax.axvline(xi, linewidth=1, linestyle=":", label=f"ξ={xi:.3g}")
            ax.grid(True, linestyle="--", linewidth=0.5)
            ax.legend()
            st.pyplot(fig)

            # Tabla de nodos
            st.subheader("Nodos y valores usados")
            st.dataframe(pd.DataFrame({"x_i": xs, "y_i": ys}), use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Error: {e}")

st.caption("Autores: Diego Bari, Florencia Bird, Matias Gomila, Juan Manuel Nugnes, Nicolas Quatraro, Agustin Sturba")
# Ejecutar:  streamlit run numerical_methods_streamlit.py