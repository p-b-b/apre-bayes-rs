// import numpy as np

// class Feature:
//     def parse_value(self, value):
//         return value

//     def make_array(self, values):
//         pass

// class FloatFeature(Feature):
//     def make_array(self, values):
//         return np.array(values)

// class IntFeature(Feature):
//     def make_array(self, values):
//         return np.array(values, dtype=np.int32)

// class CategoryFeature(IntFeature):
//     def __init__(self, categories):
//         super().__init__()
//         self.categories = categories

//     def parse_value(self, value):
//         return self.categories[value]

// def main():
//     with open("in.txt", encoding="utf-8") as f:
//         features = []
//         feature_defs = []
//         lines = f.readlines()
//         line_iter = iter(lines)
//         while line_iter:
//             line = next(line_iter).strip()
//             if not line:
//                 continue

//             if line == "-":
//                 break

//             feat_type = line[0]
//             match feat_type:
//                 case "f":
//                     feature_defs.append(FloatFeature())
//                 case "i":
//                     feature_defs.append(IntFeature())
//                 case "c":
//                     categories = line[2:].split(" ")
//                     feature_defs.append(
//                         CategoryFeature({c: i for i, c in enumerate(categories)})
//                     )

//         while line_iter:
//             line = next(line_iter).strip()

//             x_feats = line.split(" ")
//             for i, feat in enumerate(x_feats):
//                 features[i].append(feat)

//         features = [np.array(feat) for feat in features]

//     print(features)

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    str::FromStr,
    vec,
};

use crabtime::output;

#[derive(Clone, Debug, PartialEq)]
enum Category {
    N,
    P,
}

impl FromStr for Category {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "N" => Ok(Category::N),
            "P" => Ok(Category::P),
            _ => Err("Invalid category".to_owned()),
        }
    }
}

macro_rules! parseable_tuple_struct_with_derives {
    (
        $(#[$meta:meta])*
        $name:ident($($t:ty),+ $(,)?)
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        struct $name($($t),+);

        impl std::str::FromStr for $name {
            type Err = Box<dyn std::error::Error>;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                let parts: Vec<&str> = s.split(' ').collect();
                let mut iter = parts.iter();

                Ok($name(
                    $(
                        iter.next()
                            .ok_or("Not enough values")?
                            .trim()
                            .parse::<$t>()?
                    ),+
                ))
            }
        }
    };
}
parseable_tuple_struct_with_derives!(Observation(f64, f64, usize, usize, usize, Category));

// impl std::str::FromStr for Observation {
//     type Err = Box<dyn std::error::Error>;

//     fn from_str(s: &str) -> Result<Self, Self::Err> {
//         let parts: Vec<&str> = s.split(',').collect();

//         if parts.len() != 6 {
//             return Err("Expected 6 comma-separated values".into());
//         }

//         Ok((
//             parts[0].trim().parse()?,
//             parts[1].trim().parse()?,
//             parts[2].trim().parse()?,
//             parts[3].trim().parse()?,
//             parts[4].trim().parse()?,
//             parts[5].trim().parse()?,
//         ))
//     }
// }

// macro_rules! print_maybe {
//     ($val:expr $(, $fmt:expr)?) => {
//         match ($($fmt)?) {
//             Some(fmt) => println!("{}: {}", fmt, $val),
//             None => println!("{}", $val),
//         }
//     };
// }

// macro_rules! print_maybe2 {
//     (rea $val:expr) => {
//         println!("{}", $val)
//     };
// }

macro_rules! index_values {
    ($a:expr, [$($x:tt),+]) => {
        {
            const COUNT: usize = [$($x),+].len();
            let res: Vec<[_; COUNT]> = $a.iter().map(|obs| [$(
                obs.$x,
            )+]).collect();
            res
        }
    };
}

// macro_rules! index_values2 {
//     ($a:expr, $b:expr) => {
//         {
//             const COUNT: usize = [$($x),+].len();

//             let res: Vec<[_; COUNT]> = $a.iter().map(|obs| [$(
//                 obs.$x,
//             )+]).collect();
//             res
//         }
//     };
// }

pub enum VarSet<const T: usize> {
    Normal([f64; T], [[f64; T]; T]),
    Categorical(Vec<BTreeMap<usize, usize>>, Vec<usize>),
}

impl<const T: usize> VarSet<T> {
    fn new_categorical(observations: Vec<[usize; T]>) -> Self {
        // let observations = index_values!(observations, [2, 3]);
        // let mut value_maps: Vec<HashMap<usize, usize>> = Vec::with_capacity(T);
        let mut value_maps: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(T);
        for _ in 0..T {
            value_maps.push(BTreeMap::new());
        }

        for obs in observations.iter() {
            for (i, v) in obs.iter().enumerate() {
                let count = value_maps[i].len();
                value_maps[i].insert(*v, count);
            }
        }

        for i in 0..T {
            for (j, (_, value)) in value_maps[i].iter_mut().enumerate() {
                // s[j].insert(*key, j);
                *value = j;
            }
        }

        let total_values: usize = value_maps.iter().map(BTreeMap::len).product();
        let mut counts: Vec<usize> = vec![0; total_values];

        for obs in observations.iter() {
            let mut index = 0;
            let mut stride = 1;
            for (i, k) in obs.iter().enumerate() {
                let id = value_maps[i].get(k).unwrap();
                index += id * stride;
                stride *= value_maps[i].len();
            }

            counts[index] += 1;
        }

        VarSet::Categorical(value_maps, counts)
    }

    fn new_normal(values: Vec<[f64; T]>) -> Self {
        let count = values.len();

        let mut mean: [f64; T] = [0.; T];
        let mut covariances: [[f64; T]; T] = [[0.; T]; T];

        for i in 0..count {
            for j in 0..T {
                mean[j] += values[i][j];

                for k in 1..T {
                    covariances[j][k] += values[i][j] * values[i][k];
                }
            }
        }

        for j in 0..T {
            mean[j] /= count as f64;

            for k in 1..T {
                covariances[j][k] /= count as f64;
                covariances[j][k] -= mean[j] * mean[k];
            }
        }

        // valid_values: [Vec<usize>; T],
        // ocurrences: Vec<usize>,
        VarSet::Normal(mean, covariances)
    }
}

#[crabtime::expression]
#[macro_export]
fn example(indices: Vec<usize>) {
    use crabtime::output;
    // output! { 3 };
    for i in 0..indices.len() {
        output!(i,);
    }
    // output!("");
}

fn main() {
    let file_path = "in.txt";
    let file_str = fs::read_to_string(file_path).expect("Could not read file");
    let mut observations = vec![];

    for line in file_str.lines().map(str::trim) {
        let obs = Observation::from_str(line).expect(&format!("Could not parse line {line}"));
        observations.push(obs);
    }

    for obs in observations.iter() {
        println!(
            "{:.3} {:.3} {} {} {} {:?}",
            obs.0, obs.1, obs.2, obs.3, obs.4, obs.5
        );
    }

    let group_1_2 = VarSet::new_normal(index_values!(observations, [0, 1]));
    let group_3_4 = VarSet::new_categorical(index_values!(observations, [2, 3]));
    let group_5 = VarSet::new_categorical(index_values!(observations, [4]));

    for grp in va {
        match grp {
            VarSet::Normal(_, _) => todo!(),
            VarSet::Categorical(btree_maps, items) => todo!(),
        }
    }

    // let a = gen_expr!(32);

    /*

    P(y_6 | y_1, y_2, y_3, y_4, y_5) =
        = P(y_1, y_2, y_3, y_4, y_5 | y_6) * P(y_6) / P(y_1, y_2, y_3, y_4, y_5)
        = P(y_1, y_2 | y_6) P(y_3, y_4 | y_6) P(y_5 | y_6) P(y_6) / P(y_1, y_2, y_3, y_4, y_5)

     */
}
