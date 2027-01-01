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

//! Partition a validated, maturity-sorted chain for carry, spline and audit.

use std::collections::BTreeMap;

use crate::ir::chain::PreparedChain;
use crate::ir::chain::PreparedExpiry;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::UnderlyingKind;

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
        input_index: usize,
        label: Option<String>,
        maturity: f64,
    },
}

impl DeliveryKey {
    /// Scoring and anchoring identify the same contracts, but match time differently.
    pub(in crate::ir) fn matches_contract(
        &self,
        spec: ContractSpec,
        expiry: &PreparedExpiry<'_>,
    ) -> bool {
        match (self, spec.underlying(), expiry.delivery) {
            (Self::Spot, UnderlyingKind::Spot, _) => true,
            (Self::Named(id), UnderlyingKind::Futures, Some(other)) => id == other,
            (Self::Unnamed { label, .. }, UnderlyingKind::Futures, None) => {
                label.as_deref() == expiry.label
            }
            _ => false,
        }
    }

    /// Only an independent future with no label needs its original maturity to roll.
    fn matches_anchor(&self, spec: ContractSpec, expiry: &PreparedExpiry<'_>) -> bool {
        self.matches_contract(spec, expiry)
            && match self {
                Self::Unnamed {
                    label: None,
                    maturity,
                    ..
                } => expiry.matches_maturity(*maturity),
                _ => true,
            }
    }
}

/// Consecutive expiries in one delivery, in maturity order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DeliveryPair {
    earlier: usize,
    later: usize,
}

impl DeliveryPair {
    pub(crate) fn earlier(self) -> usize {
        self.earlier
    }

    pub(crate) fn later(self) -> usize {
        self.later
    }
}

/// A nonempty view of expiry data in one delivery, retaining chain indices.
pub(crate) struct DeliverySlice<'a, T> {
    group: &'a DeliveryGroup,
    all: &'a [T],
}

impl<'a, T> DeliverySlice<'a, T> {
    pub(crate) fn group(&self) -> &'a DeliveryGroup {
        self.group
    }

    pub(crate) fn len(&self) -> usize {
        self.group.expiries.len()
    }

    pub(crate) fn get(&self, local: usize) -> (usize, &'a T) {
        let index = self.group.expiries[local];
        (index, &self.all[index])
    }

    pub(crate) fn last(&self) -> (usize, &'a T) {
        self.get(self.len() - 1)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &'a T)> + 'a + use<'a, T> {
        let all = self.all;
        self.group.expiries.iter().map(move |&i| (i, &all[i]))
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

    /// Spot shares one chain-wide group, so it cannot isolate a delivery failure.
    pub(crate) fn input_indices(&self, chain: &PreparedChain<'_>) -> impl Iterator<Item = usize> {
        let members = match self.key {
            DeliveryKey::Spot => &[][..],
            _ => self.expiries(),
        };
        members.iter().map(|&j| chain.expiries[j].input_index)
    }

    pub(crate) fn first_expiry(&self) -> usize {
        self.expiries[0]
    }

    pub(crate) fn last_expiry(&self) -> usize {
        self.expiries[self.expiries.len() - 1]
    }

    pub(crate) fn tail_expiries(&self) -> &[usize] {
        &self.expiries[1..]
    }

    pub(crate) fn slice<'a, T>(&'a self, all: &'a [T]) -> DeliverySlice<'a, T> {
        DeliverySlice { group: self, all }
    }

    pub(crate) fn display_name(&self) -> String {
        match self.key() {
            DeliveryKey::Spot => "spot".to_owned(),
            DeliveryKey::Named(id) => format!("delivery {id:?}"),
            DeliveryKey::Unnamed {
                input_index,
                maturity,
                ..
            } => {
                format!("expiry {input_index} (maturity {maturity})")
            }
        }
    }

    fn calendar_pairs(&self) -> impl Iterator<Item = DeliveryPair> + '_ {
        self.expiries.windows(2).map(|pair| DeliveryPair {
            earlier: pair[0],
            later: pair[1],
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DeliveryCalendar {
    groups: Vec<DeliveryGroup>,
    expiry_group: Vec<DeliveryGroupId>,
    pairs: Vec<DeliveryPair>,
    skipped_pairs: usize,
}

impl DeliveryCalendar {
    pub(crate) fn new(spec: ContractSpec, expiries: &[PreparedExpiry<'_>]) -> Self {
        Self::from_entries(
            spec,
            expiries
                .iter()
                .map(|e| (e.input_index, e.maturity, e.label, e.delivery)),
        )
    }

    pub(crate) fn from_entries<'a>(
        spec: ContractSpec,
        entries: impl ExactSizeIterator<Item = (usize, f64, Option<&'a str>, Option<&'a str>)>,
    ) -> Self {
        let mut groups = Vec::new();
        let mut expiry_group = Vec::with_capacity(entries.len());
        let mut spot = None;
        let mut named = BTreeMap::new();
        for (j, (input_index, maturity, label, delivery)) in entries.enumerate() {
            let next = DeliveryGroupId(groups.len());
            let mut create_group = |key| {
                groups.push(DeliveryGroup {
                    id: next,
                    key,
                    expiries: vec![j],
                });
                next
            };
            let id = match (spec.underlying(), delivery) {
                (UnderlyingKind::Spot, _) => {
                    *spot.get_or_insert_with(|| create_group(DeliveryKey::Spot))
                }
                (UnderlyingKind::Futures, Some(name)) => *named
                    .entry(name)
                    .or_insert_with(|| create_group(DeliveryKey::Named(name.to_owned()))),
                (UnderlyingKind::Futures, None) => create_group(DeliveryKey::Unnamed {
                    input_index,
                    label: label.map(str::to_owned),
                    maturity,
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
        let adjacent = pairs
            .iter()
            .filter(|pair| pair.later == pair.earlier + 1)
            .count();
        let skipped_pairs = expiry_group.len() - 1 - adjacent;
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

    pub(crate) fn pairs(&self) -> &[DeliveryPair] {
        &self.pairs
    }

    pub(crate) fn skipped_pairs(&self) -> usize {
        self.skipped_pairs
    }

    pub(crate) fn matching_group(
        &self,
        spec: ContractSpec,
        expiry: &PreparedExpiry<'_>,
    ) -> Option<DeliveryGroupId> {
        self.groups
            .iter()
            .find(|group| group.key().matches_anchor(spec, expiry))
            .map(DeliveryGroup::id)
    }
}
