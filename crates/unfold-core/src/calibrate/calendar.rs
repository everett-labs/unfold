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

//! Continuous calendar comparisons for one joint program.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use crate::calibrate::config::GAP;
use crate::calibrate::probe::CalendarCut;
use crate::ir::chain::DeliveryPair;
use crate::ir::spline::CallSpline;
use crate::pricing::calendar::violations;

pub(super) struct Refinement {
    rows: BTreeMap<(DeliveryPair, u64), Source>,
    refresh: bool,
}

pub(super) struct Separation {
    pub(super) violations: usize,
    pub(super) additions: Vec<CalendarCut>,
}

impl Refinement {
    pub(super) fn new(refresh: bool) -> Self {
        Self {
            rows: BTreeMap::new(),
            refresh,
        }
    }

    pub(super) fn insert(&mut self, cut: &CalendarCut) -> bool {
        // An actual peak supersedes a speculative bracket at the same
        // coordinate, even when the comparison is already in the QP.
        self.rows
            .insert((cut.pair, cut.x.to_bits()), Source::Peak)
            .is_none()
    }

    pub(super) fn seeds(
        self,
        discovered: Vec<CalendarCut>,
        binding: impl Fn(&CalendarCut) -> bool,
    ) -> impl Iterator<Item = CalendarCut> {
        discovered.into_iter().filter(move |cut| {
            matches!(self.rows[&(cut.pair, cut.x.to_bits())], Source::Peak) || binding(cut)
        })
    }

    pub(super) fn separate(
        &mut self,
        pair: DeliveryPair,
        curves: &[CallSpline],
        round: usize,
    ) -> Option<Separation> {
        let (early, late) = (&curves[pair.earlier], &curves[pair.later]);
        let peaks = violations(early, late, GAP)?;
        // A repeated violation still needs another solve, even when its
        // comparison is already present. Count only violations from the scan.
        let mut result = Separation {
            violations: peaks.len(),
            additions: Vec::with_capacity(peaks.len()),
        };
        for (x, gap) in peaks {
            let cut = CalendarCut { pair, x };
            if self.insert(&cut) {
                result.additions.push(cut);
            }
            // Uncertified spot surfaces can have many moving peaks. Keep
            // only the observed comparisons until that program settles.
            if round == 0 || self.refresh {
                continue;
            }
            // At a local maximum the early-minus-late gap falls to zero
            // about this far away under its quadratic approximation.
            let curvature = late.density(x) - early.density(x);
            if !curvature.is_finite() || curvature <= 0. {
                continue;
            }
            let radius = (2. * gap / curvature).sqrt().min(0.01 * x);
            for t in [-1., -0.5, -0.25, 0.25, 0.5, 1.] {
                let cut = CalendarCut {
                    pair,
                    x: x + t * radius,
                };
                if !cut.x.is_finite() {
                    continue;
                }
                if let Entry::Vacant(entry) = self.rows.entry((pair, cut.x.to_bits())) {
                    entry.insert(Source::Bracket);
                    result.additions.push(cut);
                }
            }
        }
        Some(result)
    }
}

enum Source {
    Peak,
    Bracket,
}

#[cfg(test)]
mod tests {
    use std::array;

    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle;
    use crate::ir::chain::CalendarEntry;
    use crate::ir::chain::DeliveryCalendar;

    fn pairs(style: ExerciseStyle) -> [DeliveryPair; 2] {
        let calendar = DeliveryCalendar::from_entries(
            ContractSpec::linear_spot(style),
            (0..3).map(|i| CalendarEntry {
                input_index: i,
                maturity: (i + 1) as f64,
                label: None,
                delivery: None,
            }),
        );
        calendar.pairs().try_into().unwrap()
    }

    // Each adjacent gap is (r² - (x - center)²) / 16. Binary fractions
    // put the peak and the two contacts exactly on representable strikes.
    fn smiles(center: f64, r: f64) -> [CallSpline; 3] {
        let u = center - 0.5;
        array::from_fn(|i| {
            let weight = i as f64 / 16.;
            let put = 0.0625 + weight * (u * u - r * r);
            let call = 0.0625 + weight * ((1. - u).powi(2) - r * r);
            let piece = [0.5 + put, -0.875 - 2. * weight * u, 0.375 + weight, 0.];
            CallSpline::from_pieces(vec![0.5, 1.5], vec![piece], put, call, 2., 1.)
        })
    }

    #[test]
    fn uncertifiable_pair_fails_separation_without_adding_rows() {
        let [pair, _] = pairs(ExerciseStyle::European);
        let mut curves = smiles(1., 1. / 128.);
        curves[pair.later].right = f64::NAN;
        let mut calendar = Refinement::new(false);
        assert!(calendar.separate(pair, &curves, 0).is_none());
        assert!(calendar.rows.is_empty());
    }

    #[test]
    fn moving_european_peak_brackets_both_contacts_once_per_pair() {
        let [first, second] = pairs(ExerciseStyle::European);
        let r = 1. / 128.;
        let mut calendar = Refinement::new(false);
        // A prior comparison one ULP above the new right contact must
        // neither replace that contact nor be emitted a second time.
        let neighbor = CalendarCut {
            pair: first,
            x: f64::from_bits((1_f64 + r).to_bits() + 1),
        };
        assert!(calendar.insert(&neighbor));
        assert!(!calendar.insert(&neighbor));
        let initial = calendar.separate(first, &smiles(1. - r, r), 0).unwrap();
        assert_eq!(initial.additions.len(), 1);
        assert_eq!(initial.additions[0].x, 1. - r);

        let moved = smiles(1., r);
        for pair in [first, second] {
            let scan = calendar.separate(pair, &moved, 1).unwrap();
            assert_eq!(scan.violations, 1);
            let xs: Vec<_> = scan.additions.iter().map(|cut| cut.x).collect();
            assert_eq!(xs.contains(&(1. - r)), pair == second, "{xs:?}");
            assert!(xs.contains(&1.) && xs.contains(&(1. + r)), "{xs:?}");
            // The solver failed to clear this peak. No row is new, but
            // reporting zero here would let an uncertified surface pass.
            let repeat = calendar.separate(pair, &moved, 2).unwrap();
            assert_eq!(repeat.violations, 1);
            assert!(repeat.additions.is_empty());
        }
    }

    #[test]
    fn a_peak_on_a_previous_bracket_survives_even_when_it_finishes_slack() {
        let [pair, _] = pairs(ExerciseStyle::American);
        let r = 1. / 128.;
        let mut calendar = Refinement::new(false);
        let mut cuts = calendar
            .separate(pair, &smiles(1., r), 1)
            .unwrap()
            .additions;
        // The next peak falls exactly on the half-radius sample. One
        // outer contact stays binding and the other samples go slack.
        let moved = 1. + r / 2.;
        let next = calendar.separate(pair, &smiles(moved, r / 2.), 2).unwrap();
        cuts.extend(next.additions);
        let seeds: Vec<_> = calendar
            .seeds(cuts, |cut| cut.x == 1. + r)
            .map(|cut| cut.x)
            .collect();
        assert_eq!(seeds, [1., moved, 1. + r]);
    }

    #[test]
    fn spot_refresh_adds_only_observed_peaks_even_when_they_move() {
        let [pair, _] = pairs(ExerciseStyle::American);
        let mut calendar = Refinement::new(true);
        let r = 1. / 128.;
        for (round, center) in [1., 1. + r, 1. + r / 2.].into_iter().enumerate() {
            let scan = calendar.separate(pair, &smiles(center, r), round).unwrap();
            assert_eq!(scan.violations, 1);
            assert_eq!(scan.additions.len(), 1);
            assert_eq!(scan.additions[0].x, center);
        }
    }
}
