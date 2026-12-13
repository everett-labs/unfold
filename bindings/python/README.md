# Unfold for Python

`unfold-py` fits option quotes and computes prices, implied volatility and
risk-neutral distributions. No third-party Python runtime dependencies.

## Quick start

```sh
python -m pip install unfold-py
```

```python
from unfold_py import call, put, unfold

fit = unfold({
    "spec": {"exercise": "european", "underlying": "spot", "settlement": "linear"},
    "tick": 0.01,
    "expiries": [{
        "maturity": 90 / 365,
        "quotes": [
            call( 90, 10.55, 10.65), put( 90,  0.65,  0.75),
            call( 95,  6.77,  6.87), put( 95,  1.82,  1.92),
            call(100,  3.90,  4.00), put(100,  3.90,  4.00),
            call(105,  1.99,  2.09), put(105,  6.94,  7.04),
            call(110,  0.89,  0.99), put(110, 10.79, 10.89),
        ],
    }],
})

e = fit.surface.expiries[0]
e.price("call", 102.5)             # 2.853987
e.iv(102.5)                        # 0.199986
e.distribution.prob_above(102.5)   # 0.378786
e.sample([95, 100, 105], fields=["iv", "density"])
```

Maturities are in years. IV and rates are decimals. Missing values are `None`.
For American options, inspect `fit.surface.carry.dividends` and use
`e.early_exercise_premium("put", e.forward)` to isolate the exercise premium.

## Run locally

From the repository root with CPython 3.9+ and Rust 1.85+ installed, run

```sh
cd bindings/python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2'
maturin develop --release
python examples/quickstart.py
python examples/carry.py
python -m unittest discover -s tests
```
