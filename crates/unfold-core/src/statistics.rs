// Copyright 2026 Everett Labs Developers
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

//! Order statistics used to set robust scales in the fit.

/// Sort the sample in place and average the middle pair for even lengths.
pub(crate) fn median(vals: &mut [f64]) -> f64 {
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
pub(crate) fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Mean of the central half of the weight, splitting boundary observations.
pub(crate) fn central_half(mut points: Vec<(f64, f64)>) -> Option<(f64, f64)> {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total = points.iter().map(|p| p.1).sum::<f64>();
    if total <= 0. {
        return None;
    }
    let mut sum = 0.;
    let mut value = 0.;
    for (w, weight) in points {
        let next = sum + weight;
        let overlap = next.min(0.75 * total) - sum.max(0.25 * total);
        if overlap > 0. {
            value += w * overlap;
        }
        sum = next;
    }
    Some((value / (0.5 * total), total))
}

#[cfg(test)]
mod tests {
    use super::median;

    #[test]
    fn median_survives_overflow_of_the_middle_pair_sum() {
        assert_eq!(median(&mut [1e308, 1e308]), 1e308);
    }
}
