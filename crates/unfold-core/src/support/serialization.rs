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

//! Finite-number serialization shared by input quotes and surface snapshots.

use std::result;

use serde::Serialize;
use serde::Serializer;
use serde::ser::Error;

// serde_json would encode NaN and infinity as null, indistinguishable from a missing quote.
pub(crate) fn serialize_finite<T, S>(value: &T, serializer: S) -> result::Result<S::Ok, S::Error>
where
    T: Copy + Into<Option<f64>> + Serialize,
    S: Serializer,
{
    if (*value).into().is_some_and(|x| !x.is_finite()) {
        return Err(S::Error::custom("non-finite floating-point value"));
    }

    value.serialize(serializer)
}
