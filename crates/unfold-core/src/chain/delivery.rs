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

//! Partition a validated, maturity-sorted chain for carry, prior, spline and audit.

use std::collections::BTreeMap;

use super::ContractSpec;
use super::ExpiryQuotes;
use super::UnderlyingKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DeliveryGroupId(usize);

impl DeliveryGroupId {
    pub(crate) fn index(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone)]
pub(crate) enum DeliveryKey {
    Spot,
    Named(String),
    Unnamed {
        label: Option<String>,
        maturity: f64,
    },
}

impl DeliveryKey {
    /// Scoring and anchoring identify the same contracts, but match time differently.
    pub(crate) fn matches_contract(&self, spec: ContractSpec, expiry: &ExpiryQuotes) -> bool {
        match (self, spec.underlying(), expiry.delivery.as_deref()) {
            (Self::Spot, UnderlyingKind::Spot, _) => true,
            (Self::Named(id), UnderlyingKind::Futures, Some(other)) => id == other,
            (Self::Unnamed { label, .. }, UnderlyingKind::Futures, None) => *label == expiry.label,
            _ => false,
        }
    }

    /// Only an independent future with no label needs its original maturity to roll.
    fn matches_anchor(&self, spec: ContractSpec, expiry: &ExpiryQuotes) -> bool {
        self.matches_contract(spec, expiry)
            && match self {
                Self::Unnamed {
                    label: None,
                    maturity,
                } => expiry.matches_maturity(*maturity),
                _ => true,
            }
    }
}

/// Members are always nonempty and ordered by increasing maturity.
#[derive(Debug, Clone)]
pub(crate) struct DeliveryGroup {
    id: DeliveryGroupId,
    key: DeliveryKey,
    expiries: Vec<usize>,
}

impl DeliveryGroup {
    pub(crate) fn id(&self) -> DeliveryGroupId {
        self.id
    }

    pub(crate) fn key(&self) -> &DeliveryKey {
        &self.key
    }

    pub(crate) fn expiries(&self) -> &[usize] {
        &self.expiries
    }

    pub(crate) fn first_expiry(&self) -> usize {
        self.expiries[0]
    }

    pub(crate) fn tail_expiries(&self) -> &[usize] {
        &self.expiries[1..]
    }

    pub(crate) fn calendar_pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.expiries.windows(2).map(|pair| (pair[0], pair[1]))
    }

    pub(crate) fn display_name(&self) -> String {
        match self.key() {
            DeliveryKey::Spot => "spot".to_owned(),
            DeliveryKey::Named(id) => format!("delivery {id:?}"),
            DeliveryKey::Unnamed { maturity, .. } => {
                format!("expiry {} (maturity {maturity})", self.first_expiry())
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DeliveryCalendar {
    groups: Vec<DeliveryGroup>,
    expiry_group: Vec<DeliveryGroupId>,
    pairs: Vec<(usize, usize)>,
    skipped_pairs: usize,
}

impl DeliveryCalendar {
    pub(super) fn new(spec: ContractSpec, expiries: &[&ExpiryQuotes]) -> Self {
        let mut groups = Vec::new();
        let mut expiry_group = Vec::with_capacity(expiries.len());
        let mut spot = None;
        let mut named = BTreeMap::new();
        for (j, expiry) in expiries.iter().enumerate() {
            let next = DeliveryGroupId(groups.len());
            let mut create_group = |key| {
                groups.push(DeliveryGroup {
                    id: next,
                    key,
                    expiries: vec![j],
                });
                next
            };
            let id = match (spec.underlying(), expiry.delivery.as_deref()) {
                (UnderlyingKind::Spot, _) => {
                    *spot.get_or_insert_with(|| create_group(DeliveryKey::Spot))
                }
                (UnderlyingKind::Futures, Some(name)) => *named
                    .entry(name)
                    .or_insert_with(|| create_group(DeliveryKey::Named(name.to_owned()))),
                (UnderlyingKind::Futures, None) => create_group(DeliveryKey::Unnamed {
                    label: expiry.label.clone(),
                    maturity: expiry.maturity,
                }),
            };
            if id != next {
                groups[id.index()].expiries.push(j);
            }
            expiry_group.push(id);
        }
        let mut pairs: Vec<_> = groups
            .iter()
            .flat_map(DeliveryGroup::calendar_pairs)
            .collect();
        pairs.sort_unstable();
        // A comparison spanning another delivery does not cover either adjacent transition.
        let adjacent = pairs.iter().filter(|&&(j, k)| k == j + 1).count();
        let skipped_pairs = expiries.len() - 1 - adjacent;
        Self {
            groups,
            expiry_group,
            pairs,
            skipped_pairs,
        }
    }

    pub(crate) fn groups(&self) -> &[DeliveryGroup] {
        &self.groups
    }

    pub(crate) fn group(&self, id: DeliveryGroupId) -> &DeliveryGroup {
        &self.groups[id.index()]
    }

    pub(crate) fn group_of(&self, expiry: usize) -> &DeliveryGroup {
        self.group(self.expiry_group[expiry])
    }

    pub(crate) fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    pub(crate) fn skipped_pairs(&self) -> usize {
        self.skipped_pairs
    }

    pub(crate) fn matching_group(
        &self,
        spec: ContractSpec,
        expiry: &ExpiryQuotes,
    ) -> Option<DeliveryGroupId> {
        self.groups
            .iter()
            .find(|group| group.key().matches_anchor(spec, expiry))
            .map(DeliveryGroup::id)
    }
}
