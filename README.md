# Open Methods – Numerical Analysis (Math 3)

Interactive Streamlit application comparing the Newton-Raphson and Secant methods.

## Features
- User-defined mathematical function and numerical parameters
- Newton-Raphson and Secant root-finding methods
- Iteration tables with approximate error and residual
- Execution-time and iteration-count comparison
- Optional absolute and relative true error when a reference root is known
- Convergence and function plots
- CSV export for comparison results and all iteration rows
- Restricted mathematical-expression parser (no arbitrary Python evaluation)

## Setup

Install Python, then run:

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run open_methods_gui.py
```

## Function syntax
Use `x**2` for powers and write multiplication explicitly, e.g. `2*x`.

Supported functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`,
`cosh`, `tanh`, `exp`, `log`, `sqrt`, and `abs`.

Constants: `pi`, `E`.

Trigonometric functions use radians.

## Notes
- Numerical methods are not guaranteed to converge for every function or initial guess.
- Execution-time measurements depend on the computer and system load.
- A small residual is not always the same as a small true error.
