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

//! Crate-internal test helpers shared across unit test modules.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::chain::OptionChain;

pub(crate) fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(format!("{name}.json"));
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_slice::<Fixture>(&data)
        .unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
        .input
}
