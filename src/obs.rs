use core::panic;
use std::{collections::HashMap, fmt::Display, ops::Range};

#[derive(Clone, Copy)]
pub enum ObsValue {
    Numerical(f64),
    Categorical(usize),
}

impl Display for ObsValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ObsValue::Numerical(val) => val.fmt(f),
            ObsValue::Categorical(val) => val.fmt(f),
        }
    }
}

impl From<ObsValue> for f64 {
    fn from(val: ObsValue) -> Self {
        match val {
            ObsValue::Numerical(val) => val,
            ObsValue::Categorical(val) => val as f64,
        }
    }
}

impl From<ObsValue> for usize {
    fn from(value: ObsValue) -> Self {
        match value {
            ObsValue::Numerical(_) => panic!("Cannot cast Numerical to usize"),
            ObsValue::Categorical(val) => val,
        }
    }
}

impl ObsValue {
    pub(crate) fn as_int(observations: &[[ObsValue; 1]]) -> Vec<usize> {
        observations.iter().map(|e| e[0].into()).collect()
    }

    pub(crate) fn filter_dataset<const T: usize>(
        observations: &[Vec<ObsValue>],
        indices: &[usize; T],
    ) -> Vec<[ObsValue; T]> {
        observations
            .iter()
            .map(|obs| Self::filter_obs(obs, indices))
            .collect()
    }

    pub(crate) fn filter_obs<const T: usize>(
        obs: &Vec<ObsValue>,
        indices: &[usize; T],
    ) -> [ObsValue; T] {
        indices.map(|i| obs[i])
    }
}

#[derive(Clone)]
pub enum ObsType {
    Numerical,
    Categorical(HashMap<String, usize>),
}

impl ObsType {
    pub fn make_categorical<const T: usize>(values: [&str; T]) -> ObsType {
        let mut map = HashMap::new();
        for (i, val) in values.iter().enumerate() {
            map.insert(val.to_string(), i);
        }

        Self::Categorical(map)
    }

    pub fn make_categorical_range(values: Range<usize>) -> ObsType {
        let mut map = HashMap::new();
        for (i, val) in values.enumerate() {
            map.insert(val.to_string(), i);
        }

        Self::Categorical(map)
    }

    pub fn parse(&self, s: &str) -> Result<ObsValue, Box<dyn std::error::Error>> {
        match self {
            ObsType::Numerical => Ok(ObsValue::Numerical(s.parse()?)),
            ObsType::Categorical(map) => Ok(ObsValue::Categorical(
                *map.get(s).ok_or("Invalid categorical value")?,
            )),
        }
    }

    pub fn parse_list(
        s: &str,
        format: &Vec<ObsType>,
    ) -> Result<Vec<ObsValue>, Box<dyn std::error::Error>> {
        let parts: Vec<&str> = s.split(' ').collect();

        if parts.len() != format.len() {
            return Err(format!("Expected {} values", format.len()).into());
        }

        format
            .iter()
            .zip(parts)
            .map(|(fmt, str)| fmt.parse(str))
            .collect()
    }
}
