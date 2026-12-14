"""
OPEN METHODS – NUMERICAL ANALYSIS (MATH 3)
Enhanced interactive application:
Newton-Raphson + Secant, iteration tables, error analysis,
execution-time comparison, convergence plots, and CSV export.

Install:
    pip install streamlit numpy pandas sympy matplotlib

Run:
    streamlit run open_methods_gui.py
"""

import ast
import math
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import sympy as sp
import streamlit as st
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# 1. SAFE MATHEMATICAL EXPRESSION PARSER
# -------------------------------------------------------------------

x_symbol = sp.Symbol("x")

FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
}

CONSTANTS = {"pi": sp.pi, "E": sp.E}


def _ast_to_sympy(node):
    """Convert a restricted Python expression AST to a SymPy expression."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return sp.sympify(node.value)
        raise ValueError("Only numeric constants are allowed.")

    if isinstance(node, ast.Name):
        if node.id == "x":
            return x_symbol
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise ValueError(f"Unknown name '{node.id}'. Use x and supported functions only.")

    if isinstance(node, ast.BinOp):
        left = _ast_to_sympy(node.left)
        right = _ast_to_sympy(node.right)
        operations = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
            ast.Pow: lambda a, b: a ** b,
            ast.Mod: lambda a, b: sp.Mod(a, b),
        }
        operation = operations.get(type(node.op))
        if operation is None:
            raise ValueError("Unsupported operator.")
        return operation(left, right)

    if isinstance(node, ast.UnaryOp):
        value = _ast_to_sympy(node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise ValueError("Unsupported unary operator.")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise ValueError("Unsupported function. Check the supported function list.")
        if node.keywords or len(node.args) != 1:
            raise ValueError("Functions must have exactly one argument, e.g. sin(x).")
        return FUNCTIONS[node.func.id](_ast_to_sympy(node.args[0]))

    raise ValueError("Invalid expression. Use arithmetic operators and supported functions only.")


def compile_function(expression: str):
    """Return a SymPy expression, f(x), and f'(x) from safe user input."""
    if not expression or len(expression) > 300:
        raise ValueError("Enter a function containing 1–300 characters.")

    try:
        tree = ast.parse(expression, mode="eval")
        expr = _ast_to_sympy(tree.body)
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid function: {exc}") from exc

    if expr.free_symbols - {x_symbol}:
        raise ValueError("Use x as the only variable.")

    derivative_expr = sp.diff(expr, x_symbol)
    f_raw = sp.lambdify(x_symbol, expr, modules=["numpy"])
    df_raw = sp.lambdify(x_symbol, derivative_expr, modules=["numpy"])

    def checked(raw_function, value):
        try:
            result = float(raw_function(float(value)))
        except Exception as exc:
            raise ValueError(f"Function could not be evaluated at x = {value:.8g}: {exc}") from exc
        if not math.isfinite(result):
            raise ValueError(f"Non-finite function value at x = {value:.8g}.")
        return result

    return expr, derivative_expr, lambda value: checked(f_raw, value), lambda value: checked(df_raw, value)


# -------------------------------------------------------------------
# 2. NUMERICAL METHODS
# -------------------------------------------------------------------

def _validate_common(tolerance: float, max_iterations: int):
    if not math.isfinite(float(tolerance)) or tolerance <= 0:
        raise ValueError("Tolerance must be a positive finite number.")
    if int(max_iterations) < 1:
        raise ValueError("Maximum iterations must be at least 1.")


def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> Dict:
    """Solve f(x)=0 using Newton-Raphson."""
    _validate_common(tolerance, max_iterations)
    x = float(x0)
    if not math.isfinite(x):
        raise ValueError("Initial guess must be finite.")

    fx = f(x)
    rows = [{
        "Iteration": 0, "x": x, "f(x)": fx, "f'(x)": df(x),
        "Approx. Error (%)": np.nan, "Residual |f(x)|": abs(fx),
    }]

    if abs(fx) <= tolerance:
        return {"method": "Newton-Raphson", "root": x, "converged": True,
                "iterations": 0, "rows": rows, "message": "Initial guess satisfies tolerance."}

    for iteration in range(1, int(max_iterations) + 1):
        derivative = df(x)
        if abs(derivative) < 1e-14:
            raise ZeroDivisionError(
                f"Derivative is too close to zero at x = {x:.10g}. Try another initial guess."
            )

        x_new = x - fx / derivative
        if not math.isfinite(x_new):
            raise ValueError(f"Non-finite result at iteration {iteration}.")

        fx_new = f(x_new)
        relative_error = (
            abs((x_new - x) / x_new) * 100 if abs(x_new) > 1e-14
            else abs(x_new - x) * 100
        )
        rows.append({
            "Iteration": iteration, "x": x_new, "f(x)": fx_new,
            "f'(x)": df(x_new), "Approx. Error (%)": relative_error,
            "Residual |f(x)|": abs(fx_new),
        })

        x, fx = x_new, fx_new
        if abs(fx) <= tolerance:
            return {"method": "Newton-Raphson", "root": x, "converged": True,
                    "iterations": iteration, "rows": rows,
                    "message": "Converged: residual is within tolerance."}

    return {"method": "Newton-Raphson", "root": x, "converged": False,
            "iterations": int(max_iterations), "rows": rows,
            "message": "Maximum iterations reached before meeting tolerance."}


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> Dict:
    """Solve f(x)=0 using the Secant method."""
    _validate_common(tolerance, max_iterations)
    previous, current = float(x0), float(x1)

    if not math.isfinite(previous) or not math.isfinite(current):
        raise ValueError("Initial guesses must be finite.")
    if previous == current:
        raise ValueError("The two initial guesses must be different.")

    f_previous, f_current = f(previous), f(current)
    rows = [
        {"Iteration": 0, "x": previous, "f(x)": f_previous,
         "Approx. Error (%)": np.nan, "Residual |f(x)|": abs(f_previous)},
        {"Iteration": 1, "x": current, "f(x)": f_current,
         "Approx. Error (%)": (
             abs((current - previous) / current) * 100 if abs(current) > 1e-14
             else abs(current - previous) * 100
         ), "Residual |f(x)|": abs(f_current)},
    ]

    if abs(f_previous) <= tolerance:
        return {"method": "Secant", "root": previous, "converged": True,
                "iterations": 0, "rows": rows[:1],
                "message": "First initial guess satisfies tolerance."}
    if abs(f_current) <= tolerance:
        return {"method": "Secant", "root": current, "converged": True,
                "iterations": 0, "rows": rows,
                "message": "Second initial guess satisfies tolerance."}

    for iteration in range(1, int(max_iterations) + 1):
        denominator = f_current - f_previous
        if abs(denominator) < 1e-14:
            raise ZeroDivisionError(
                "Secant denominator is too close to zero. Try different initial guesses."
            )

        new = current - f_current * (current - previous) / denominator
        if not math.isfinite(new):
            raise ValueError(f"Non-finite result at iteration {iteration}.")

        f_new = f(new)
        relative_error = (
            abs((new - current) / new) * 100 if abs(new) > 1e-14
            else abs(new - current) * 100
        )
        rows.append({
            "Iteration": iteration + 1, "x": new, "f(x)": f_new,
            "Approx. Error (%)": relative_error, "Residual |f(x)|": abs(f_new),
        })

        previous, f_previous = current, f_current
        current, f_current = new, f_new

        if abs(f_current) <= tolerance:
            return {"method": "Secant", "root": current, "converged": True,
                    "iterations": iteration, "rows": rows,
                    "message": "Converged: residual is within tolerance."}

    return {"method": "Secant", "root": current, "converged": False,
            "iterations": int(max_iterations), "rows": rows,
            "message": "Maximum iterations reached before meeting tolerance."}


# -------------------------------------------------------------------
# 3. ANALYSIS HELPERS
# -------------------------------------------------------------------

def observed_orders(rows: List[Dict]) -> List[float]:
    """Estimate local convergence order from successive absolute step errors."""
    xs = [float(row["x"]) for row in rows]
    errors = [abs(xs[i] - xs[i - 1]) for i in range(1, len(xs))]
    estimates = []
    for i in range(2, len(errors)):
        e0, e1, e2 = errors[i - 2:i + 1]
        if min(e0, e1, e2) > 1e-15 and e0 != e1 and e1 != e2:
            denominator = math.log(e1 / e0)
            if abs(denominator) > 1e-14:
                value = math.log(e2 / e1) / denominator
                if math.isfinite(value) and 0 < value < 10:
                    estimates.append(value)
    return estimates


def result_summary(method: str, result: Dict, f, elapsed: float, true_root=None):
    root = result["root"]
    residual = abs(f(root))
    summary = {
        "Method": method,
        "Approximate Root": root,
        "Residual |f(root)|": residual,
        "Iterations": result["iterations"],
        "Execution Time (ms)": elapsed * 1000,
        "Converged": result["converged"],
        "Theoretical Order": "2 (Quadratic)" if method == "Newton-Raphson" else "≈1.618 (Superlinear)",
    }
    if true_root is not None:
        summary["Absolute True Error"] = abs(root - true_root)
        summary["Relative True Error (%)"] = (
            abs((root - true_root) / true_root) * 100 if abs(true_root) > 1e-14
            else abs(root - true_root) * 100
        )
    orders = observed_orders(result["rows"])
    summary["Observed Order (estimate)"] = float(np.mean(orders)) if orders else np.nan
    return summary


# -------------------------------------------------------------------
# 4. STREAMLIT INTERFACE
# -------------------------------------------------------------------

st.set_page_config(
    page_title="Open Methods | Numerical Analysis",
    page_icon="∑",
    layout="wide",
)

st.title("∑ Open Methods Solver")
st.subheader("Numerical Analysis – Math 3")
st.markdown(
    "An interactive solver and comparison tool for **Newton-Raphson** and "
    "**Secant** methods. Enter your own equation and parameters."
)

with st.sidebar:
    st.header("Problem Inputs")
    example = st.selectbox(
        "Choose an example",
        [
            "Custom function",
            "x**3 - x - 2",
            "cos(x) - x",
            "exp(-x) - x",
            "x**2 - 4",
            "sin(x) - 0.5",
        ],
    )
    default_function = "x**3 - x - 2" if example == "Custom function" else example
    function_input = st.text_input("Function f(x)", value=default_function)

    st.caption("Supported: +, -, *, /, **, sin, cos, tan, exp, log, sqrt, abs, pi, E")
    tolerance_input = st.selectbox(
        "Tolerance",
        [1e-4, 1e-6, 1e-8, 1e-10, 1e-12],
        index=1,
        format_func=lambda value: f"{value:.0e}",
    )
    maximum_iterations = st.number_input(
        "Maximum iterations", min_value=1, max_value=1000, value=100, step=1
    )

    st.divider()
    st.subheader("Newton-Raphson")
    newton_initial = st.number_input("Initial guess (x0)", value=1.5, format="%.8f")

    st.divider()
    st.subheader("Secant")
    secant_initial_0 = st.number_input("First guess (x0)", value=1.0, format="%.8f")
    secant_initial_1 = st.number_input("Second guess (x1)", value=2.0, format="%.8f")

    st.divider()
    use_true_root = st.checkbox("I know the exact root (optional)")
    true_root = None
    if use_true_root:
        true_root = st.number_input("Exact / reference root", value=1.0, format="%.12f")

    solve_button = st.button("Solve and Compare", type="primary", use_container_width=True)

st.info(
    "Tip: Write powers using **, for example x**2. Write multiplication explicitly, "
    "for example 2*x. Trigonometric functions use radians."
)

if solve_button:
    try:
        expression, derivative_expression, function, derivative = compile_function(function_input)
        results = {}
        timings = {}
        errors = {}

        # Run each method independently so one failure does not hide the other result.
        try:
            start = time.perf_counter()
            results["Newton-Raphson"] = newton_raphson(
                function, derivative, newton_initial,
                tolerance_input, int(maximum_iterations)
            )
            timings["Newton-Raphson"] = time.perf_counter() - start
        except Exception as exc:
            errors["Newton-Raphson"] = str(exc)

        try:
            start = time.perf_counter()
            results["Secant"] = secant(
                function, secant_initial_0, secant_initial_1,
                tolerance_input, int(maximum_iterations)
            )
            timings["Secant"] = time.perf_counter() - start
        except Exception as exc:
            errors["Secant"] = str(exc)

        st.divider()
        st.header("Mathematical Model")
        st.latex("f(x) = " + sp.latex(expression))
        st.latex("f'(x) = " + sp.latex(derivative_expression))

        for method_name, message in errors.items():
            st.error(f"{method_name}: {message}")

        if results:
            st.header("Results")
            columns = st.columns(len(results))
            for column, (method_name, result) in zip(columns, results.items()):
                with column:
                    st.subheader(method_name)
                    st.metric("Approximate root", f"{result['root']:.12g}")
                    st.metric("Iterations", result["iterations"])
                    st.metric("Residual", f"{abs(function(result['root'])):.3e}")
                    st.metric("Execution time", f"{timings[method_name] * 1000:.3f} ms")
                    if result["converged"]:
                        st.success("Converged")
                    else:
                        st.warning("Not converged")
                    st.caption(result["message"])

            st.header("Performance Comparison")
            summaries = [
                result_summary(name, result, function, timings[name], true_root)
                for name, result in results.items()
            ]
            comparison_df = pd.DataFrame(summaries)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

            if len(results) == 2:
                fastest = min(timings, key=timings.get)
                fewer_iterations = min(results, key=lambda name: results[name]["iterations"])
                st.caption(f"Fastest measured run: **{fastest}**. "
                           f"Fewer iterations: **{fewer_iterations}**. "
                           "Execution time can vary between runs and computers.")

            st.header("Iteration Details")
            tabs = st.tabs(list(results.keys()))
            for tab, (method_name, result) in zip(tabs, results.items()):
                with tab:
                    st.dataframe(pd.DataFrame(result["rows"]), use_container_width=True, hide_index=True)
                    if len(result["rows"]) > 1:
                        st.caption(
                            "Approx. Error (%) is based on consecutive approximations. "
                            "Residual is |f(x)|."
                        )

            st.header("Convergence Analysis")
            fig_error, ax_error = plt.subplots(figsize=(9, 4.5))
            for method_name, result in results.items():
                iteration_rows = result["rows"]
                iteration_numbers = [row["Iteration"] for row in iteration_rows]
                residuals = [max(row["Residual |f(x)|"], 1e-16) for row in iteration_rows]
                ax_error.semilogy(iteration_numbers, residuals, marker="o", label=method_name)
            ax_error.set_xlabel("Iteration")
            ax_error.set_ylabel("Residual |f(x)| (log scale)")
            ax_error.set_title("Convergence: Residual vs. Iteration")
            ax_error.grid(True, which="both", alpha=0.3)
            ax_error.legend()
            st.pyplot(fig_error)
            plt.close(fig_error)

            st.header("Function Graph")
            root_values = [item["root"] for item in results.values()]
            all_points = [newton_initial, secant_initial_0, secant_initial_1] + root_values
            left, right = min(all_points) - 3, max(all_points) + 3
            if not math.isfinite(left) or not math.isfinite(right) or right - left > 100:
                left, right = -10, 10

            x_values = np.linspace(left, right, 600)
            y_values = []
            for value in x_values:
                try:
                    y = function(float(value))
                    y_values.append(y if math.isfinite(y) and abs(y) < 1e8 else np.nan)
                except Exception:
                    y_values.append(np.nan)

            fig_function, ax_function = plt.subplots(figsize=(9, 4.5))
            ax_function.plot(x_values, y_values, label="f(x)")
            ax_function.axhline(0, linewidth=1, color="black")
            for method_name, result in results.items():
                root = result["root"]
                try:
                    ax_function.scatter([root], [function(root)], s=65, label=f"{method_name} root")
                except Exception:
                    pass
            ax_function.set_xlabel("x")
            ax_function.set_ylabel("f(x)")
            ax_function.set_title("Function and Approximate Roots")
            ax_function.grid(True, alpha=0.3)
            ax_function.legend()
            st.pyplot(fig_function)
            plt.close(fig_function)

            # Combine all iteration tables into one downloadable file.
            all_iterations = []
            for method_name, result in results.items():
                for row in result["rows"]:
                    all_iterations.append({"Method": method_name, **row})
            iteration_df = pd.DataFrame(all_iterations)

            download_col1, download_col2 = st.columns(2)
            with download_col1:
                st.download_button(
                    "Download comparison (CSV)",
                    data=comparison_df.to_csv(index=False).encode("utf-8"),
                    file_name="open_methods_comparison.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with download_col2:
                st.download_button(
                    "Download all iterations (CSV)",
                    data=iteration_df.to_csv(index=False).encode("utf-8"),
                    file_name="open_methods_iterations.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    except Exception as exc:
        st.error(f"Input Error: {exc}")


# -------------------------------------------------------------------
# 5. THEORY AND FORMULA REFERENCE
# -------------------------------------------------------------------

st.divider()
st.header("Methods Overview")

with st.expander("Newton-Raphson Method"):
    st.latex(r"x_{n+1}=x_n-\frac{f(x_n)}{f'(x_n)}")
    st.write(
        "Uses one initial guess and the derivative of the function. "
        "It often converges quadratically near a simple root when the initial "
        "guess is suitable and the derivative is not close to zero."
    )

with st.expander("Secant Method"):
    st.latex(r"x_{n+1}=x_n-\frac{f(x_n)(x_n-x_{n-1})}{f(x_n)-f(x_{n-1})}")
    st.write(
        "Uses two initial guesses and estimates the slope from two points. "
        "It does not require an explicit derivative and typically has superlinear convergence."
    )

with st.expander("Comparison"):
    st.markdown(
        """
        | Criterion | Newton-Raphson | Secant |
        |---|---|---|
        | Initial guesses | One | Two |
        | Derivative | Required | Not required |
        | Typical order near a simple root | 2 (quadratic) | About 1.618 (superlinear) |
        | Main numerical risk | Derivative near zero | Denominator near zero |
        """
    )

with st.expander("How to read the error measures"):
    st.write(
        "**Approximate Error (%)** compares consecutive estimates. "
        "**Residual** is |f(x)| at the computed root. "
        "If an exact/reference root is supplied, the app also reports absolute "
        "and relative true error. A small residual does not always mean a small "
        "true error for every poorly conditioned problem."
    )

st.caption(
    "Educational tool: convergence is not guaranteed for every function or initial guess. "
    "Execution-time measurements are affected by the computer and system load."
)
