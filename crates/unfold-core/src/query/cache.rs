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

//! Lazily computed per-expiry and per-delivery query state.

use std::fmt;
use std::ops::Deref;
use std::sync::OnceLock;

use crate::ir::surface::SurfaceRef;
use crate::pricing::american::Anchor;
use crate::pricing::american::ExerciseGridMode;
use crate::pricing::american::PricingSurface;
use crate::pricing::american::TreeClocks;
use crate::support::numerics::Pchip;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tails {
    pub(crate) below: f64,
    pub(crate) above: f64,
}

impl Tails {
    pub(crate) const NAN: Self = Self {
        below: f64::NAN,
        above: f64::NAN,
    };

    // For small differences, integrate directly to avoid cancellation.
    pub(crate) fn interval(self, right: Self) -> Option<f64> {
        let mass = if self.below > right.above {
            self.above - right.above
        } else {
            right.below - self.below
        };
        (mass >= 1e-6).then_some(mass)
    }
}

/// Integrate from both wings once per expiry. Normalizing the accumulated
/// mass keeps the CDF continuous across knots despite solver residuals.
#[derive(Clone, Debug)]
pub(crate) struct Cumulative {
    pub(crate) nodes: Vec<Tails>,
    pub(crate) total: f64,
    pub(crate) valid: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct QueryCache {
    pub(super) cumulative: Vec<OnceLock<Cumulative>>,
    pub(super) tail_deltas: Vec<OnceLock<(f64, f64)>>,
    anchor_clocks: Vec<OnceLock<Option<Pchip>>>,
    tree_clocks: TreeClocks,
}

impl QueryCache {
    pub(crate) fn new(data: SurfaceRef<'_>) -> Self {
        let n = data.n_expiries();
        Self {
            cumulative: vec![OnceLock::new(); n],
            tail_deltas: vec![OnceLock::new(); n],
            anchor_clocks: vec![OnceLock::new(); data.carry().calendar.groups().len()],
            tree_clocks: TreeClocks::new(data),
        }
    }

    pub(crate) fn debug_fields(&self, surface: &mut fmt::DebugStruct<'_, '_>) {
        surface
            .field("cumulative", &self.cumulative)
            .field("anchor_clocks", &self.anchor_clocks)
            .field("tail_deltas", &self.tail_deltas)
            .field("tree_clocks", &self.tree_clocks);
    }

    pub(crate) fn view<'a>(
        &'a self,
        data: SurfaceRef<'a>,
        min_tree_steps: usize,
    ) -> QuerySurface<'a> {
        QuerySurface {
            pricing: PricingSurface {
                data,
                clocks: &self.tree_clocks,
                mode: ExerciseGridMode::Refined,
                min_tree_steps,
            },
            cache: self,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QuerySurface<'a> {
    pub(crate) pricing: PricingSurface<'a>,
    pub(crate) cache: &'a QueryCache,
}

impl<'a> Deref for QuerySurface<'a> {
    type Target = PricingSurface<'a>;
    fn deref(&self) -> &Self::Target {
        &self.pricing
    }
}

impl<'a> QuerySurface<'a> {
    pub(crate) fn anchor(self) -> Anchor<'a> {
        Anchor {
            data: self.data,
            clocks: &self.cache.anchor_clocks,
        }
    }
}
