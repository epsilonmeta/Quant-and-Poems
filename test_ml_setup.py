"""Smoke test for the 'ml' environment.

Run with:   conda activate ml
            python test_ml_setup.py

Each check imports a library and does a tiny piece of real work with it,
so a pass means the package is installed AND working, not just importable.
"""
import importlib
import platform
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
results = []


def check(name):
    """Decorator: run a test function, record PASS / FAIL / SKIP and timing."""
    def wrap(fn):
        t0 = time.time()
        try:
            detail = fn() or ""
            status = "PASS"
        except SkipTest as e:
            status, detail = "SKIP", str(e)
        except Exception as e:  # noqa: BLE001 - we want to report every failure
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        results.append((name, status, f"{time.time() - t0:5.1f}s", detail))
        return fn
    return wrap


class SkipTest(Exception):
    pass


def version(mod):
    return importlib.import_module(mod).__version__


print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()}  ({sys.executable})\n")

# ----------------------------------------------------------------- core stack
@check("numpy / scipy")
def _():
    import numpy as np
    from scipy import linalg, stats
    A = np.random.default_rng(0).normal(size=(50, 50))
    assert np.allclose(linalg.inv(A) @ A, np.eye(50), atol=1e-8)
    assert abs(stats.norm.cdf(1.96) - 0.975) < 1e-3
    return f"numpy {np.__version__}, scipy {version('scipy')}"


@check("pandas")
def _():
    import pandas as pd
    df = pd.DataFrame({"g": list("abab"), "x": [1, 2, 3, 4]})
    assert df.groupby("g").x.sum().to_dict() == {"a": 4, "b": 6}
    return pd.__version__


@check("matplotlib / seaborn / plotly")
def _():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    import seaborn as sns
    fig, ax = plt.subplots(); sns.lineplot(x=[0, 1], y=[0, 1], ax=ax); plt.close(fig)
    go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
    return f"mpl {matplotlib.__version__}, sns {sns.__version__}, plotly {version('plotly')}"


@check("sympy (symbolic maths)")
def _():
    import sympy as sp
    x = sp.symbols("x")
    assert sp.integrate(sp.exp(-x**2), (x, -sp.oo, sp.oo)) == sp.sqrt(sp.pi)
    return sp.__version__


# ------------------------------------------------------- classical ML / stats
@check("scikit-learn (KNN on iris)")
def _():
    import sklearn
    from sklearn.datasets import load_iris
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = load_iris(return_X_y=True)
    acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(15)), X, y, cv=5).mean()
    assert acc > 0.9
    return f"{sklearn.__version__}, 5-fold CV accuracy {acc:.3f}"


@check("statsmodels (OLS)")
def _():
    import numpy as np
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    x = rng.normal(size=200); y = 2 + 3 * x + rng.normal(scale=0.1, size=200)
    beta = sm.OLS(y, sm.add_constant(x)).fit().params
    assert np.allclose(beta, [2, 3], atol=0.05)
    return f"{sm.__version__ if hasattr(sm, '__version__') else version('statsmodels')}, beta = {beta.round(3)}"


@check("ISLP (Hastie et al. companion)")
def _():
    from ISLP import load_data
    df = load_data("Auto")
    assert len(df) > 300
    return f"{version('ISLP')}, Auto data {df.shape}"


# ------------------------------------------------------------------ boosting
def _boost_data():
    from sklearn.datasets import make_classification
    return make_classification(n_samples=500, n_features=10, random_state=0)


@check("xgboost")
def _():
    import xgboost as xgb
    X, y = _boost_data()
    acc = xgb.XGBClassifier(n_estimators=50, verbosity=0).fit(X, y).score(X, y)
    return f"{xgb.__version__}, train acc {acc:.3f}"


@check("lightgbm")
def _():
    import lightgbm as lgb
    X, y = _boost_data()
    acc = lgb.LGBMClassifier(n_estimators=50, verbose=-1).fit(X, y).score(X, y)
    return f"{lgb.__version__}, train acc {acc:.3f}"


@check("catboost")
def _():
    import catboost
    X, y = _boost_data()
    acc = catboost.CatBoostClassifier(iterations=50, verbose=0).fit(X, y).score(X, y)
    return f"{catboost.__version__}, train acc {acc:.3f}"


# ------------------------------------------------------------- deep learning
@check("PyTorch (fit y = 3x + 1)")
def _():
    import torch
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 100).unsqueeze(1); y = 3 * x + 1
    model = torch.nn.Linear(1, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(300):
        opt.zero_grad(); loss = torch.nn.functional.mse_loss(model(x), y); loss.backward(); opt.step()
    w, b = model.weight.item(), model.bias.item()
    assert abs(w - 3) < 0.05 and abs(b - 1) < 0.05
    dev = "CUDA" if torch.cuda.is_available() else "CPU"
    return f"{torch.__version__} on {dev}, learned w={w:.3f} b={b:.3f}"


@check("TensorFlow / Keras (fit y = 3x + 1)")
def _():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import numpy as np
    import tensorflow as tf
    tf.random.set_seed(0)
    x = np.linspace(-1, 1, 100).reshape(-1, 1).astype("float32"); y = 3 * x + 1
    model = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.SGD(0.1), loss="mse")
    model.fit(x, y, epochs=150, verbose=0)
    w, b = (v.numpy().ravel()[0] for v in model.layers[0].weights)
    assert abs(w - 3) < 0.05 and abs(b - 1) < 0.05
    return f"{tf.__version__}, learned w={w:.3f} b={b:.3f}"


# ------------------------------------------------------------ tuning / explain
@check("optuna + shap")
def _():
    import optuna
    import shap
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(); study.optimize(lambda t: (t.suggest_float("x", -5, 5) - 2) ** 2, n_trials=40)
    assert abs(study.best_params["x"] - 2) < 0.5
    return f"optuna {optuna.__version__} (found x={study.best_params['x']:.2f}), shap {shap.__version__}"


# ------------------------------------------------------------------- jupyter
@check("Jupyter kernel 'ml' registered")
def _():
    from jupyter_client.kernelspec import KernelSpecManager
    specs = KernelSpecManager().find_kernel_specs()
    assert "ml" in specs, f"kernels found: {list(specs)}"
    return f"kernels: {', '.join(sorted(specs))}"


# ------------------------------------------------------- Wolfram / Mathematica
@check("Mathics3 (open-source Wolfram language)")
def _():
    # Mathics3 10.0.1 bug: MathicsSession only loads its built-ins after a KeyError,
    # but now gets a ValueError, so we load them explicitly first.
    from mathics.core.load_builtin import import_and_load_builtins
    import_and_load_builtins()
    from mathics.session import MathicsSession
    s = MathicsSession()
    out = s.evaluate("ToString[Integrate[x^2 Sin[x], x], InputForm]").value
    assert "Cos" in out, out
    from importlib.metadata import version as pkg_version
    return f"{pkg_version('Mathics3')}, Integrate[x^2 Sin[x], x] -> {out}"


@check("wolframclient -> Wolfram Engine")
def _():
    from wolframclient import __version__ as wc_version
    from wolframclient.evaluation import WolframLanguageSession
    from wolframclient.language import wlexpr
    from wolframclient.utils.environment import find_default_kernel_path
    kernel = find_default_kernel_path()
    if not kernel:
        raise SkipTest(f"wolframclient {wc_version} installed, but no Wolfram Engine kernel found")
    session = WolframLanguageSession(kernel)
    try:
        session.start(block=True, timeout=60)
        out = session.evaluate(wlexpr("ToString[Integrate[x^2 Sin[x], x], InputForm]"))
    except Exception as e:  # an unactivated engine refuses to start
        raise SkipTest(f"kernel found at {kernel} but did not start ({type(e).__name__}). "
                       "Activate once with:  wolframscript -activate")
    finally:
        session.terminate()
    return f"wolframclient {wc_version}, engine says: {out}"


# --------------------------------------------------------------------- report
width = max(len(r[0]) for r in results)
print("\n" + "=" * 100)
for name, status, t, detail in results:
    print(f"{status:4s}  {name:<{width}}  {t}  {detail}")
print("=" * 100)
n_fail = sum(r[1] == "FAIL" for r in results)
n_skip = sum(r[1] == "SKIP" for r in results)
print(f"{len(results) - n_fail - n_skip} passed, {n_fail} failed, {n_skip} skipped")
sys.exit(1 if n_fail else 0)
