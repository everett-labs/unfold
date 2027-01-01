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

use std::fmt;

use exn::Exn;

use crate::api::carry::CarryCurve;
use crate::api::expiry::Expiry;
use crate::api::expiry::InterpolatedExpiry;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::spline::ExpirySpline;
use crate::ir::surface::FittedSurface;
use crate::ir::surface::SurfaceRef;
use crate::query::audit::validate_restored;
use crate::query::cache::QueryCache;
use crate::query::cache::QuerySurface;
use crate::query::carry::CarryQuery;
use crate::query::expiry::expiry_by_label;
use crate::query::expiry::interpolate_expiry;
use crate::query::expiry::interpolate_expiry_with;
use crate::query::expiry::listed_expiries;
use crate::query::expiry::listed_expiry;
use crate::snapshot::SurfaceSnapshot;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

/// Fitted option prices and risk-neutral distributions across maturities.
///
/// Use [`Self::expiries`] to visit each maturity, [`Self::expiry_by_label`] to
/// find a named one, or [`Self::carry`] for the full forward curve.
/// Query other maturities with [`Self::interpolate_expiry`]. Save the fit
/// with [`Self::to_snapshot`] and restore it with [`Self::from_snapshot`].
///
/// Each expiry has its own cubic call spline. At each boundary the analytic
/// tail matches the price, slope and density. Within a delivery, later splines
/// cover at least the earlier normalized strike range and their tails decay
/// at the same rate or more slowly.
#[derive(Clone)]
pub struct Surface {
    carry: CarryCurve,
    spec: ContractSpec,
    quote_selection: Vec<ResolvedQuoteSelection>,
    slices: Vec<ExpirySpline>,
    solver_tol: f64,
    default_min_tree_steps: usize,
    cache: QueryCache,
}

impl fmt::Debug for Surface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Keep the published diagnostic format independent of cache ownership.
        let mut surface = f.debug_struct("Surface");
        surface
            .field("refine_exercise", &self.spec.is_american())
            .field("carry", &self.carry)
            .field("spec", &self.spec)
            .field("quote_selection", &self.quote_selection)
            .field("default_min_tree_steps", &self.default_min_tree_steps)
            .field("slices", &self.slices)
            .field("solver_tol", &self.solver_tol);
        self.cache.debug_fields(&mut surface);
        surface.finish()
    }
}

impl Surface {
    pub(crate) fn new(
        data: FittedSurface,
        cache: QueryCache,
        default_min_tree_steps: usize,
    ) -> Self {
        let FittedSurface {
            carry,
            spec,
            quote_selection,
            slices,
            solver_tol,
        } = data;
        Self {
            carry: CarryCurve { data: carry },
            spec,
            quote_selection,
            slices,
            solver_tol,
            cache,
            default_min_tree_steps,
        }
    }

    pub(crate) fn view(&self) -> QuerySurface<'_> {
        let data = SurfaceRef {
            carry: &self.carry.data,
            spec: self.spec,
            quote_selection: &self.quote_selection,
            slices: &self.slices,
            solver_tol: self.solver_tol,
        };
        self.cache.view(data, self.default_min_tree_steps)
    }

    /// Number of distinct fitted maturities.
    pub fn n_expiries(&self) -> usize {
        self.slices.len()
    }

    /// Times to expiry in years, in the same order as [`Self::expiries`].
    /// Returns the same slice as [`CarryCurve::maturities`].
    pub fn maturities(&self) -> &[f64] {
        self.carry.maturities()
    }

    /// Forward prices, rates and dividends in the same expiry order as [`Self::maturities`].
    pub fn carry(&self) -> &CarryCurve {
        &self.carry
    }

    /// Contract conventions used to fit and reprice the chain.
    pub fn spec(&self) -> ContractSpec {
        self.spec
    }

    /// Resolved rule for reporting strike ranges and scoring quotes. Returns
    /// [`QuoteSelection::ContractDefault`] when the rule varies by delivery.
    /// The default American joint fit considers all listed quotes even
    /// when only OTM quotes are scored.
    pub fn quote_selection(&self) -> QuoteSelection {
        self.view().quote_selection()
    }
}

impl Surface {
    /// Fitted expiry at a zero-based index in ascending maturity order.
    /// Returns `None` if the index is out of bounds.
    pub fn expiry(&self, index: usize) -> Option<Expiry<'_>> {
        listed_expiry(self.view(), index).map(|inner| Expiry { inner })
    }

    /// Find a fitted expiry by its exact, case-sensitive label.
    /// Expiries without a label are skipped.
    pub fn expiry_by_label(&self, label: &str) -> Option<Expiry<'_>> {
        expiry_by_label(self.view(), label).map(|inner| Expiry { inner })
    }

    /// All fitted expiries in ascending maturity order, including unlabelled ones.
    ///
    /// ```
    /// # fn example(surface: &unfold_core::Surface) {
    /// for expiry in surface.expiries() {
    ///     println!("T={} F={}", expiry.maturity(), expiry.forward());
    /// }
    /// # }
    /// ```
    pub fn expiries(&self) -> impl ExactSizeIterator<Item = Expiry<'_>> + DoubleEndedIterator {
        listed_expiries(self.view()).map(|inner| Expiry { inner })
    }
}

impl Surface {
    /// Interpolate with default carry settings through the last listed expiry.
    /// Positive maturities before the first expiry require an available spot price:
    /// linear spot uses the fitted spot, inverse spot requires `spot_ref`, and
    /// futures do not support short-end extrapolation.
    pub fn interpolate_expiry(&self, maturity: f64) -> Result<InterpolatedExpiry<'_>> {
        interpolate_expiry(self.view(), maturity).map(|inner| InterpolatedExpiry { inner })
    }

    /// Blend at fixed strike-to-forward ratio using the delivery's ATM variance clock.
    /// Before the first expiry, contract its log returns by the square root
    /// of relative maturity and recenter to preserve the forward. This requires
    /// an available spot price as in [`Self::interpolate_expiry`].
    pub fn interpolate_expiry_with(
        &self,
        maturity: f64,
        query: CarryQuery<'_>,
    ) -> Result<InterpolatedExpiry<'_>> {
        interpolate_expiry_with(self.view(), maturity, query)
            .map(|inner| InterpolatedExpiry { inner })
    }
}

impl Surface {
    /// Export fitted values without serializing caches.
    pub fn to_snapshot(&self) -> SurfaceSnapshot {
        self.into()
    }

    /// Restore a supported, consistent snapshot without refitting.
    /// Restoration enforces a minimum curve safety standard. Surfaces that fail
    /// shape audits may not be restorable.
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for unsupported
    /// versions or inconsistent data. This does not run a calendar or American audit.
    pub fn from_snapshot(snapshot: SurfaceSnapshot) -> Result<Self> {
        snapshot.try_into()
    }
}

impl From<&Surface> for SurfaceSnapshot {
    fn from(surface: &Surface) -> Self {
        SurfaceSnapshot::export(surface.view().data, surface.default_min_tree_steps)
    }
}

impl TryFrom<SurfaceSnapshot> for Surface {
    type Error = Exn<UnfoldError>;
    fn try_from(snapshot: SurfaceSnapshot) -> Result<Self> {
        let (data, steps) = snapshot.restore()?;
        let cache = QueryCache::new(data.as_ref());
        validate_restored(cache.view(data.as_ref(), steps))?;
        Ok(Self::new(data, cache, steps))
    }
}

#[cfg(test)]
use crate::ir::carry::Carry;
#[cfg(test)]
use crate::ir::spline::CallSpline;

#[cfg(test)]
impl Surface {
    pub(crate) fn from_test_fit(data: FittedSurface, steps: usize) -> Self {
        let cache = QueryCache::new(data.as_ref());
        Self::new(data, cache, steps)
    }

    pub(crate) fn into_test_fit(self) -> (FittedSurface, usize) {
        (
            FittedSurface {
                carry: self.carry.data,
                spec: self.spec,
                quote_selection: self.quote_selection,
                slices: self.slices,
                solver_tol: self.solver_tol,
            },
            self.default_min_tree_steps,
        )
    }

    pub(crate) fn with_carry(mut self, carry: Carry) -> Self {
        assert_eq!(self.maturities(), carry.maturities());
        self.carry = CarryCurve { data: carry };
        self
    }

    /// Use a real carry curve and delivery calendar with controlled spline
    /// coefficients, including violations the constrained fit would exclude.
    pub(crate) fn from_test_curves(
        chain: &crate::OptionChain,
        curves: Vec<CallSpline>,
        solver_tol: f64,
    ) -> Self {
        use crate::ir::spline::SplineSolution;
        use crate::parity::CarryConfig;
        use crate::parity::ParitySolver;

        let input = chain.prepare().unwrap();
        let carry = ParitySolver::new(&CarryConfig::default())
            .estimate(&input)
            .unwrap();
        let slices = curves
            .into_iter()
            .map(|curve| ExpirySpline {
                curve,
                width: 0.2,
                quoted_strike_range: None,
            })
            .collect();
        let data = FittedSurface::new(
            SplineSolution { slices },
            carry,
            chain.spec,
            vec![ResolvedQuoteSelection::All; input.expiries.len()],
            solver_tol,
        );
        let cache = QueryCache::new(data.as_ref());
        Self::new(data, cache, 75)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::load_fixture;

    #[test]
    fn overflowing_variance_slopes_use_clamped_calendar_time() {
        let mut chain = load_fixture("syn_american_discrete_div");
        chain.expiries.truncate(2);
        let curves = [0.01, 0.05]
            .map(|c| CallSpline::from_controls(&[0.5, 0.8, 1., 1.2, 1.5], vec![c; 7], 0., 3., 5.));
        let mut surface = Surface::from_test_curves(&chain, curves.into(), 1e-9);
        // Force an overflowing secant without changing the fitted variances.
        let step = f64::from_bits(1);
        surface.carry.data.times = vec![step, 5. * step];
        let id = surface.carry.data.calendar.group_of(0).id();
        let weight = |t| surface.view().anchor().variance_weight(id, 0, 1, t);
        assert_eq!(weight(2. * step), 0.25);
        assert_eq!(weight(0.), 0.);
        assert_eq!(weight(6. * step), 1.);
    }
}
