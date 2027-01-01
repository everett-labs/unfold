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

//! Robust statistics for sorted, unsorted and weighted observations.

/// Sort the sample in place and average the middle pair for even lengths.
pub fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        vals[n / 2 - 1].midpoint(vals[n / 2])
    }
}

/// Linearly interpolate a percentile (0 to 100) of an already sorted sample.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 || !(0.0..=100.0).contains(&p) {
        return f64::NAN;
    }
    let pos = p * (n - 1) as f64 / 100.0;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    if frac == 0.0 || sorted[lo] == sorted[hi] {
        return sorted[lo];
    }
    let (left, right) = (sorted[lo], sorted[hi]);
    let delta = right - left;
    if !delta.is_finite() {
        return (1.0 - frac) * left + frac * right;
    }
    let value = frac.mul_add(delta, left);
    if left <= right {
        value.min(right)
    } else {
        value.max(right)
    }
}

/// Mean of the central half of the weight, splitting boundary observations.
/// Requires finite values and nonnegative weights with a positive finite total.
pub fn central_half(mut points: Vec<(f64, f64)>) -> Option<(f64, f64)> {
    if points
        .iter()
        .any(|&(value, weight)| !value.is_finite() || !weight.is_finite() || weight < 0.0)
    {
        return None;
    }
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total = points.iter().map(|p| p.1).sum::<f64>();
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let mut sum: f64 = 0.0;
    let mut mean: f64 = 0.0;
    for (value, weight) in points {
        let next = (sum + weight / total).min(0.75);
        let overlap = next - sum.max(0.25);
        if overlap > 0.0 {
            // Update the mean directly so even a subnormal observation can carry the full mean.
            let share = overlap / (next - 0.25);
            let delta = value - mean;
            mean = if delta.is_infinite() {
                (1.0 - share) * mean + share * value
            } else {
                share.mul_add(delta, mean)
            };
        }
        sum = next;
        if sum == 0.75 {
            break;
        }
    }
    Some((mean, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_survives_overflow_of_the_middle_pair_sum() {
        assert_eq!(median(&mut [1e308, 1e308]), 1e308);
    }

    #[test]
    fn percentile_rejects_invalid_ranks_even_for_singletons() {
        assert!(percentile_sorted(&[], 50.0).is_nan());
        for p in [-1.0, 200.0, f64::NAN, f64::INFINITY] {
            assert!(percentile_sorted(&[1.0], p).is_nan());
            assert!(percentile_sorted(&[1.0, 2.0], p).is_nan());
        }
    }

    #[test]
    fn percentile_preserves_exact_ranks_and_equal_subnormals() {
        let mut sample = [1e300; 101];
        sample[..8].fill(0.0);
        assert_eq!(percentile_sorted(&sample, 7.0), 0.0);
        assert_eq!(percentile_sorted(&[1.0, f64::INFINITY], 0.0), 1.0);
        assert_eq!(percentile_sorted(&[1.0, 3.0], 25.0), 1.5);
        let tiny = f64::from_bits(1);
        assert_eq!(percentile_sorted(&[tiny, tiny], 50.0), tiny);
    }

    #[test]
    fn percentiles_stay_monotone_between_adjacent_floats() {
        let sample = [1.988371798195569, 1.9883717981955693];
        assert!(
            (0..=100)
                .map(|p| percentile_sorted(&sample, f64::from(p)))
                .is_sorted()
        );
    }

    #[test]
    fn central_half_preserves_extreme_values_and_weights() {
        let tiny = f64::from_bits(1);
        for point in [(f64::MAX, 4.0), (tiny, 1.0), (1.0, tiny)] {
            assert_eq!(central_half(vec![point]), Some(point));
        }
        assert_eq!(
            central_half(vec![(-f64::MAX, 1.0), (f64::MAX, 1.0)]),
            Some((0.0, 2.0))
        );
        // The central four units contain one unit at 2 and three at 6.
        assert_eq!(central_half(vec![(6.0, 5.0), (2.0, 3.0)]), Some((5.0, 8.0)));
    }

    #[test]
    fn central_half_rejects_invalid_observations_and_totals() {
        for point in [
            (1.0, -1.0),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
            (f64::NAN, 1.0),
            (f64::INFINITY, 0.0),
        ] {
            assert_eq!(central_half(vec![point, (2.0, 3.0)]), None);
        }
        assert_eq!(central_half(vec![(1.0, 0.0)]), None);
        assert_eq!(central_half(vec![(1.0, f64::MAX); 2]), None);
    }
}
