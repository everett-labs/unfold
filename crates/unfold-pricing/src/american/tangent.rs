// Copyright 2027 Everett Labs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Fixed-clock premium derivatives. Exercise ties follow continuation.

mod adjoint;
mod forward;
mod jet;
mod spot;

use crate::OptionKind;
use crate::american::lattice::MAX_VOL;
use crate::american::lattice::MIN_VOL;
use crate::american::lattice::Taper;
use crate::american::tangent::adjoint::SpotAdjoint;
use crate::american::tangent::forward::Earlier;
use crate::american::tangent::forward::TangentLattice;
use crate::american::tangent::forward::Trace;
use crate::american::tangent::jet::Jet;
use crate::american::tangent::spot::SpotSchedule;
use crate::american::tree::ExerciseTree;
use crate::american::tree::TreeSchedule;
use crate::black::MIN_VARIANCE;
use crate::black::black_price;
use crate::black::black_slopes;
use crate::black::total_variance;

pub use crate::american::tangent::forward::TraceUnavailable;
pub use crate::american::tangent::jet::ExerciseGradient;
pub use crate::american::tangent::spot::DividendSpec;
pub use crate::american::tangent::spot::SpotKnot;

pub struct Tangent {
    pub tree: ExerciseTree,
    underlying: Underlying,
    lattice: Option<TangentLattice>,
    spot_adjoint: Option<SpotAdjoint>,
}

impl Tangent {
    pub fn trace_fits(steps: usize) -> bool {
        Trace::capacity(steps).is_some()
    }

    /// Differentiate a uniform spot tree on its fixed variance clock. Supply
    /// knots through the next expiry if present, and the tree's original
    /// pre-expiry dividends in chronological order.
    pub fn spot(
        tree: ExerciseTree,
        expiry: usize,
        schedule: &TreeSchedule<'_>,
        knots: Vec<SpotKnot>,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> Self {
        let spot = SpotSchedule {
            has_published_payment: knots.get(expiry).is_some_and(|knot| knot.published),
            escrow: Jet::default(),
            knots,
            expiry,
            schedule,
            spot: Jet::spot(tree.floor.underlying),
        };
        let (lattice, spot_adjoint) = match &tree.lattice {
            Some(grid) => {
                let (lattice, input) = TangentLattice::spot(grid, spot, dividends);
                let adjoint = input.map(|input| SpotAdjoint::new(&lattice.steps, input));
                (Some(lattice), adjoint)
            }
            None => (None, None),
        };
        Self {
            tree,
            underlying: Underlying::Spot,
            lattice,
            spot_adjoint,
        }
    }

    /// Differentiate a uniform futures tree, optionally sharing one discount
    /// schedule across the maturities of the same delivery.
    pub fn futures(
        tree: ExerciseTree,
        curve: Option<&TreeSchedule<'_>>,
        expiry_discount: f64,
    ) -> Self {
        let lattice = tree.lattice.as_ref().map(|grid| match curve {
            Some(schedule) => {
                TangentLattice::futures_scheduled(grid, &tree, schedule, expiry_discount)
            }
            None => TangentLattice::futures(grid, &tree),
        });
        Self {
            tree,
            underlying: Underlying::Futures,
            lattice,
            spot_adjoint: None,
        }
    }

    /// The supplied European value is independent of the tree's Black control.
    pub fn price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> Result<TangentPrice, TraceUnavailable> {
        let sign = if kind == OptionKind::Call { 1.0 } else { -1.0 };
        let tree = &self.tree;
        let underlying = match self.underlying {
            Underlying::Spot => Jet::spot(tree.floor.underlying),
            Underlying::Futures => Jet::forward(tree.floor.underlying),
        };
        let intrinsic = underlying.payoff(sign, strike);
        let mut floor_source = None;
        let floor = match self.underlying {
            Underlying::Spot => {
                let (value, source) = tree.floor.maximum(kind, strike);
                floor_source = source;
                intrinsic.max(Jet::constant(value))
            }
            Underlying::Futures => {
                // All earlier dates share the forward. Keep the first maximizing date.
                let mut max_d = 1.0;
                for (i, &(_, d)) in tree.floor.earlier.iter().enumerate() {
                    if d > max_d {
                        max_d = d;
                        floor_source = Some(i);
                    }
                }
                intrinsic.scale(max_d)
            }
        };

        // The taper kinks at spot, while the Black fallback kinks at the forward.
        let immediate = if underlying.value == strike {
            underlying.map(0.0, 0.5 * sign)
        } else {
            intrinsic
        };
        let reference = self.reference(kind, strike, sigma, sign);
        let mut fallback = reference;
        fallback.try_exercise(intrinsic, strike);
        let lattice = self.lattice.as_ref().zip(tree.lattice.as_ref());
        let mut earlier = Earlier::default();
        let mut american = if let Some((lattice, grid)) = lattice {
            let volatility = Jet::volatility(sigma).clamp(MIN_VOL, MAX_VOL);
            let (root, slopes, trace) = lattice.rollback(
                grid,
                kind,
                sign,
                strike,
                volatility,
                self.spot_adjoint.is_some(),
            )?;
            let taper = Taper::new(
                strike,
                root.american.value,
                root.european.value,
                immediate.value,
            );
            let corrected = |american: Jet, european: Jet, immediate: Jet, reference: Jet| {
                let weight = match taper {
                    Taper::Weighted { .. } => {
                        let excess = (american - immediate).max(Jet::default());
                        let sum = excess + (american - european).max(Jet::default());
                        excess / sum
                    }
                    Taper::Full => Jet::constant(1.0),
                    Taper::Invalid => return Jet::invalid(),
                };
                american + weight * (reference - european)
            };
            let value = corrected(root.american, root.european, immediate, reference);
            if fallback.try_exercise(value, strike) {
                if let Some((schedule, trace)) = self.spot_adjoint.as_ref().zip(trace) {
                    if trace.exercised() {
                        // Seed both root values through the same taper, including its kinks.
                        let seed = corrected(
                            Jet::forward(root.american.value),
                            Jet::with_discount(root.european.value, 1.0),
                            Jet::constant(immediate.value),
                            Jet::constant(reference.value),
                        )
                        .grad;
                        earlier = schedule.backprop(
                            lattice,
                            trace,
                            kind,
                            strike,
                            seed.forward,
                            seed.discount,
                        );
                    }
                } else {
                    earlier.discounts = slopes
                        .into_iter()
                        .zip(&lattice.earlier)
                        .map(|(slope, path)| {
                            corrected(
                                Jet::with_discount(root.american.value, slope),
                                Jet::with_discount(
                                    root.european.value,
                                    root.european.value * path.control,
                                ),
                                Jet::constant(immediate.value),
                                Jet::constant(reference.value),
                            )
                            .grad
                            .discount
                        })
                        .collect();
                }
            }
            fallback
        } else if underlying.value == strike && reference.value == 0.0 {
            // Spot and forward bump independently. Futures share one coordinate.
            match self.underlying {
                Underlying::Spot => reference + immediate,
                Underlying::Futures if tree.discount < 1.0 => immediate,
                Underlying::Futures => fallback,
            }
        } else {
            fallback
        };

        for (i, (time, exercise)) in tree.earlier_exercises(kind, strike, sigma).enumerate() {
            if american.try_exercise(Jet::constant(exercise), strike) {
                let discount = tree.floor.earlier[i].1;
                american = self.black_tangent(kind, strike, sigma, sign, time, discount);
                earlier.discounts.clear();
                earlier.discounts.resize(tree.floor.earlier.len(), 0.);
                earlier.discounts[i] = american.grad.discount;
                american.grad.discount = 0.;
            }
        }
        let exercise_floor = american.try_exercise(floor, strike);
        let mut total = Jet::constant(european) + (american - reference);
        let floor_active = total.try_exercise(floor, strike);
        if floor_active || exercise_floor {
            earlier = Earlier::default();
            if let Some(i) = floor_source {
                let (forward, discount) = tree.floor.earlier[i];
                let n = tree.floor.earlier.len();
                earlier.discounts.resize(n, 0.);
                earlier.discounts[i] = kind.intrinsic(forward, strike);
                if matches!(self.underlying, Underlying::Spot) {
                    earlier.forwards.resize(n, 0.);
                    earlier.forwards[i] = discount * sign;
                }
            }
        }
        Ok(TangentPrice {
            earlier_discounts: earlier.discounts,
            earlier_forwards: earlier.forwards,
            earlier_payments: earlier.payments,
            price: total.value,
            gradient: total.grad,
            floor_active,
        })
    }

    fn reference(&self, kind: OptionKind, strike: f64, sigma: f64, sign: f64) -> Jet {
        self.black_tangent(
            kind,
            strike,
            sigma,
            sign,
            self.tree.maturity,
            self.tree.discount,
        )
    }

    fn black_tangent(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        sign: f64,
        maturity: f64,
        discount: f64,
    ) -> Jet {
        let forward = self.tree.forward;
        let variance = total_variance(sigma, maturity);
        let moneyness = strike / forward;
        let mut price = Jet::constant(black_price(
            kind, forward, strike, maturity, sigma, discount,
        ));
        price.grad.discount = black_price(kind, forward, strike, maturity, sigma, 1.0);
        if variance <= MIN_VARIANCE || moneyness <= 0.0 {
            if forward == strike {
                price.grad.forward = discount * 0.5 * sign;
            } else if sign * (forward - strike) > 0.0 {
                price.grad.forward = discount * sign;
            }
        } else {
            let (delta, density) = black_slopes(sign, moneyness, variance.sqrt());
            price.grad.forward = discount * delta;
            price.grad.volatility = discount * forward * maturity.sqrt() * density * sigma.signum();
        }
        price
    }
}

#[derive(Debug, PartialEq)]
pub struct TangentPrice {
    pub price: f64,
    /// Derivative of the premium, or of the binding exercise floor.
    pub gradient: ExerciseGradient,
    /// Earlier knots in delivery order. Empty columns are identically zero.
    pub earlier_discounts: Vec<f64>,
    pub earlier_forwards: Vec<f64>,
    pub earlier_payments: Vec<f64>,
    pub floor_active: bool,
}

enum Underlying {
    Spot,
    Futures,
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;
    use approx::assert_abs_diff_eq;

    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::american::lattice::TerminalKnot;
    use crate::american::tangent::Tangent;
    use crate::american::tangent::jet::Jet;
    use crate::american::tree::DriftModel;
    use crate::american::tree::TreeInputs;

    #[test]
    fn terminal_payoff_slopes_match_jet_bits() {
        let knot = TerminalKnot {
            time: 0.9,
            discount: 0.98,
            var_fraction: 0.0,
        };
        let values = [
            0.0,
            -0.0,
            100.,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for sign in [-1., 1.] {
            for spot in values {
                for strike in values {
                    let expected =
                        knot.discount * Jet::forward(spot).payoff(sign, strike).grad.forward;
                    let (delta, vega) = knot.slopes(sign, strike, spot, 0.);
                    assert_eq!(delta.to_bits(), expected.to_bits());
                    assert_eq!(vega.to_bits(), 0.0_f64.to_bits());
                }
            }
        }
    }

    #[test]
    fn overflowing_terminal_spots_invalidate_tangent_despite_exercise_floor() {
        let tree = TreeInputs {
            underlying: 100.0,
            forward: 100.0,
            maturity: 6.0,
            rate: 0.0,
            yield_rate: 0.0,
            dividends: vec![],
            drift: DriftModel::Futures {
                discount_schedule: None,
            },
            variance_clock: None,
            min_steps: 4096,
        }
        .prepare();
        let tangent = Tangent::futures(tree, None, 1.0);
        for (kind, strike) in [(Call, 90.0), (Put, 110.0)] {
            let result = tangent.price(kind, strike, 5.0, 1.0).unwrap();
            assert!(result.price.is_nan());
            assert!(result.gradient.forward.is_nan());
            assert!(!result.floor_active);
        }
    }

    #[test]
    fn terminal_knot_slopes_follow_black_variance_cutoff() {
        let knot = TerminalKnot {
            time: 0.9,
            discount: 0.98,
            var_fraction: 0.6,
        };
        // Just in the money, a spurious Black tangent has substantial time value sensitivity.
        let spot = 100.;
        for (kind, sign) in [(Call, 1.), (Put, -1.)] {
            let strike = spot - sign * 2.5e-7;
            let value = |s| knot.value(kind, strike, spot, s);
            let (delta, vega) = knot.slopes(sign, strike, spot, 5e-9);
            assert_eq!(
                value(5e-9),
                knot.discount * kind.intrinsic(spot, strike),
                "{kind:?}"
            );
            assert_abs_diff_eq!(delta, sign * knot.discount, epsilon = 1e-14);
            assert_eq!(vega, 0., "{kind:?}");
            let s = 2e-8;
            let h = 1e-10;
            let (_, vega) = knot.slopes(sign, strike, spot, s);
            let fd = (value(s + h) - value(s - h)) / (2. * h);
            assert!(
                fd > 0. && abs_diff_eq!(vega, fd, epsilon = 1e-4),
                "{kind:?} vega={vega} difference={fd}"
            );
        }
    }
}
