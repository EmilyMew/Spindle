//! SafeTensors metadata shared by Small and Mini. Reject duplicate tensor names.
use serde::{
    de::{MapAccess, Visitor},
    Deserialize,
};
use std::collections::HashMap;
#[derive(Deserialize)]
pub(super) struct TensorInfo {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) data_offsets: [usize; 2],
}

// A normal map deserializer silently replaces duplicate tensor names.
pub(super) struct Header;
impl<'de> Visitor<'de> for Header {
    type Value = HashMap<String, TensorInfo>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a SafeTensors header")
    }

    fn visit_map<M: MapAccess<'de>>(
        self,
        mut map: M,
    ) -> std::result::Result<Self::Value, M::Error> {
        let mut tensors = HashMap::new();
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                map.next_value::<serde::de::IgnoredAny>()?;
            } else if tensors
                .insert(name.clone(), map.next_value::<TensorInfo>()?)
                .is_some()
            {
                return Err(serde::de::Error::custom(format!("duplicate tensor {name}")));
            }
        }
        Ok(tensors)
    }
}
