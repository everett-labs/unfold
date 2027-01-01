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

//! Infer forwards F, discounts D and prepaid forwards A = D F from put-call parity.
//! Linear spot contracts also identify a spot level and discrete dividends.

mod config;
mod estimate;
mod inverse;
mod joint;
mod pairs;
mod qp;
mod screen;
mod sparse;

pub use crate::parity::config::CarryConfig;

pub(crate) use crate::parity::estimate::estimate;
pub(crate) use crate::parity::screen::ExercisePlateau;
pub(crate) use crate::parity::screen::ScreenedCarry;
pub(crate) use crate::parity::screen::screen_american;
