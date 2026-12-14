"""Independent pricing and parity checks for the European quickstart chain."""

import math


def black76(expiry, strike, iv):
    """Discounted call and put from the forward, discount factor and supplied IV."""
    forward = expiry.forward
    df = expiry.discount_factor
    std_dev = iv * math.sqrt(expiry.maturity)
    d1 = math.log(forward / strike) / std_dev + std_dev / 2
    d2 = d1 - std_dev

    def cdf(x):
        return (1 + math.erf(x / math.sqrt(2))) / 2

    call = df * (forward * cdf(d1) - strike * cdf(d2))
    put = df * (strike * cdf(-d2) - forward * cdf(-d1))
    return call, put


def assert_parity_bounds(test, quotes, prepaid, df):
    """Each bid/ask pair bounds C - P = prepaid - DF * K."""
    calls = {q["strike"]: q for q in quotes if q["kind"] == "call"}
    puts = {q["strike"]: q for q in quotes if q["kind"] == "put"}
    test.assertEqual(calls.keys(), puts.keys())
    for strike, call in calls.items():
        put = puts[strike]
        low, high = call["bid"] - put["ask"], call["ask"] - put["bid"]
        spread = prepaid - df * strike
        with test.subTest(strike=strike):
            test.assertLessEqual(low, spread)
            test.assertLessEqual(spread, high)
