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

//! Pure domain data dictionary shared across pricing, calibration, query, and snapshot layers.

pub(crate) mod carry;
pub(crate) mod chain;
pub(crate) mod contract;
pub(crate) mod prices;
pub(crate) mod spline;
pub(crate) mod surface;
