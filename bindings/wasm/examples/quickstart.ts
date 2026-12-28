import { type OptionChain, call, init, put, unfold } from "@everett-labs/unfold-js";

await init();

const chain: OptionChain = {
  spec: { exercise: "european", underlying: "spot", settlement: "linear" },
  tick: 0.01,
  expiries: [{
    maturity: 90 / 365,
    quotes: [
      call( 90, 10.55, 10.65), put( 90,  0.65,  0.75),
      call( 95,  6.77,  6.87), put( 95,  1.82,  1.92),
      call(100,  3.90,  4.00), put(100,  3.90,  4.00),
      call(105,  1.99,  2.09), put(105,  6.94,  7.04),
      call(110,  0.89,  0.99), put(110, 10.79, 10.89),
    ],
  }],
};

const fit = unfold(chain);
try {
  const e = fit.surface.expiry(0)!;
  const k = 102.5;
  const [callPrice, putPrice] = e.prices([["call", k], ["put", k]]);
  const d = e.distribution();
  const mf = e.modelFreeVariance();
  const short = fit.surface.interpolateExpiry(45 / 365);
  const grid = e.evaluate([95, 100, 105], {
    fields: ["iv", "black_call_delta"],
    basis: "spot",
  });
  console.log({
    forward: e.forward(),
    zeroRate: e.zeroRate(),
    atmIv: e.atmIv(),
    call: callPrice,
    put: putPrice,
    iv: e.iv(k),
    totalVariance: e.totalVariance(k),
    call25d: e.smileAtDelta("call", 0.25),
    blackGreeks: e.blackGreeks("call", k),
    surfaceGreeks: e.surfaceGreeks("call", k),
    dualGreeks: e.dualGreeks("call", k),
    modelFreeVol: mf.vol,
    tailShare: mf.tail_share,
    gridIv: grid.iv,
    gridDelta: grid.black_call_delta,
    density: d.density(e.forward()),
    cdf90: d.cdf(90),
    probAbove: d.probAbove(k),
    central: d.normalized().probBetween(0.9, 1.1),
    median: d.quantile(0.50),
    mode: d.mode(),
    meanAtOrBelow90: d.condition({ high: 90 }).mean(),
    forward45d: short.forward(),
    call25d45d: short.smileAtDelta("call", 0.25),
    modelFreeVol45d: short.modelFreeVariance().vol,
  });
} finally {
  fit.free();
}
