"""Fit five European call–put pairs and query a 90-day expiry."""

from unfold_py import OptionChain, call, put, unfold

# fmt: off
chain: OptionChain = {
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
    if (c25 := e.smile_at_delta("call", 0.25)) is not None:
        print(f"25D call = K {c25.strike:.2f}, IV {c25.iv:.2%}")
    if (bg := e.black_greeks("call", k)) is not None:
        print(f"Black call Greeks at {k} = delta {bg.delta:.4f}, gamma {bg.gamma:.4f}, vega {bg.vega:.2f}")
    sg = e.surface_greeks("call", k)
    print(f"Surface call Greeks at {k} = sticky delta {sg.sticky_moneyness_delta:.4f}, gamma {sg.sticky_moneyness_gamma:.4f}")
    dg = e.dual_greeks("call", k)
    print(f"Dual call Greeks at {k} = delta {dg.delta:.4f}, gamma {dg.gamma:.4f}")
    mf = e.model_free_variance()
    print(f"Model-free vol = {mf.vol:.2%}")
    if (share := mf.tail_share) is not None:
        print(f"Tail share = {share:.2%}")

    d = e.distribution
    print(f"Density at the forward = {d.density(e.forward):.4f}")
    print(f"P(S_T <= 90) = {d.cdf(90):.2%}")
    print(f"P(S_T > {k}) = {d.prob_above(k):.2%}")
    central = d.normalized().prob_between(0.9, 1.1)
    print(f"P(0.9 F < S_T <= 1.1 F) = {central:.2%}")
    if (median := d.quantile(0.50)) is not None:
        print(f"Median = {median:.2f}")
    if (mode := d.mode()) is not None:
        print(f"Mode = {mode:.2f}")
    print(f"Mean given S_T <= 90 = {d.condition(high=90).mean():.2f}")

    short = fit.surface.interpolate_expiry(45 / 365)
    print(f"45-day forward = {short.forward:.2f}")
    if (short25 := short.smile_at_delta("call", 0.25)) is not None:
        print(f"45-day 25D call = K {short25.strike:.2f}, IV {short25.iv:.2%}")
    print(f"45-day model-free vol = {short.model_free_variance().vol:.2%}")

    grid = e.evaluate([95, 100, 105], fields=["iv", "black_call_delta", "density"], basis="spot")
    for field, column in (
        ("iv", grid["iv"]),
        ("black_call_delta", grid["black_call_delta"]),
        ("density", grid["density"]),
    ):
        values = ", ".join("None" if x is None else f"{x:.4f}" for x in column)
        print(f"{field} at [95, 100, 105] = [{values}]")

    print(f"Audit passed = {fit.audit.passed}")
    print(f"Inside spread = {fit.diagnostics.quote_fit.inside_spread_pct:.2f}%")


if __name__ == "__main__":
    main()
