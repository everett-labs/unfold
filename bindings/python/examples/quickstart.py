"""Fit five European call–put pairs and query a three-month expiry."""

from unfold_core import OptionChain, call, put, unfold

# fmt: off
chain: OptionChain = {
    "spec": {"exercise": "european", "underlying": "spot", "settlement": "linear"},
    "tick": 0.01,
    "expiries": [{
        "maturity": 0.25,
        "quotes": [
            call( 90, 10.55, 10.65), put( 90,  0.65,  0.75),
            call( 95,  6.77,  6.87), put( 95,  1.82,  1.92),
            call(100,  3.90,  4.00), put(100,  3.90,  4.00),
            call(105,  1.99,  2.09), put(105,  6.94,  7.04),
            call(110,  0.89,  0.99), put(110, 10.79, 10.89),
        ],
    }],
}
# fmt: on


def main() -> None:
    fit = unfold(chain)
    e = fit.surface.expiry(0)
    assert e is not None
    print(f"Forward = {e.forward:.2f}")
    if (rate := e.zero_rate) is not None:
        print(f"Zero rate = {rate:.2%}")
    if (atm := e.atm_iv) is not None:
        print(f"ATM IV = {atm:.2%}")

    k = 102.5
    call_price, put_price = e.prices([("call", k), ("put", k)])
    print(f"Call and put at {k} = [{call_price:.2f}, {put_price:.2f}]")
    if (iv := e.iv(k)) is not None:
        print(f"IV at {k} = {iv:.2%}")
    if (variance := e.total_variance(k)) is not None:
        print(f"Total variance at {k} = {variance:.5f}")

    d = e.distribution
    print(f"Density at the forward = {d.density(e.forward):.4f}")
    print(f"P(S_T <= 90) = {d.cdf(90):.2%}")
    print(f"P(S_T > {k}) = {d.prob_above(k):.2%}")
    central = d.normalized().prob_between(0.9, 1.1)
    print(f"P(0.9 F < S_T <= 1.1 F) = {central:.2%}")
    if (median := d.quantile(0.50)) is not None:
        print(f"Median = {median:.2f}")


if __name__ == "__main__":
    main()
