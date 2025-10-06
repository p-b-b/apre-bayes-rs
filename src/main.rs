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
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    hash::{Hash, RandomState},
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

impl From<Category> for usize {
    fn from(val: Category) -> Self {
        match val {
            Category::N => 0,
            Category::P => 1,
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
                obs.$x.clone(),
            )+]).collect();
            res
        }
    };
}

trait Probability {}

pub enum VarSet<const T: usize> {
    Normal {
        mean: Vec<[f64; T]>,
        covariances: Vec<[[f64; T]; T]>,
        output_ids: BTreeSet<usize>,
    },
    Categorical {
        value_ids: Vec<BTreeMap<usize, usize>>,
        counts: Vec<usize>,
    },
}

fn vec_to_set<T>(vec: Vec<T>) -> HashSet<T>
where
    T: Eq + Hash,
{
    HashSet::from_iter(vec)
}

fn get_strides(value_ids: &Vec<BTreeMap<usize, usize>>) -> Vec<usize> {
    value_ids
        .iter()
        .scan(1, |acc, set| {
            let res = Some(*acc);
            *acc *= set.len();
            res
        })
        .collect()
}

impl<const T: usize> VarSet<T> {
    fn new_categorical(observations: Vec<[usize; T]>, outputs: Vec<usize>) -> Self {
        // let observations = index_values!(observations, [2, 3]);
        // let mut value_maps: Vec<HashMap<usize, usize>> = Vec::with_capacity(T);
        let mut value_ids: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(T + 1);
        for _ in 0..T + 1 {
            value_ids.push(BTreeMap::new());
        }

        for (obs, out) in observations.iter().zip(outputs.iter()) {
            for (i, v) in obs.iter().chain([*out].iter()).enumerate() {
                value_ids[i].insert(*v, 0);
            }
        }

        for i in 0..T + 1 {
            for (j, (_, value)) in value_ids[i].iter_mut().enumerate() {
                // s[j].insert(*key, j);
                *value = j;
            }
        }

        let total_values: usize = value_ids.iter().map(BTreeMap::len).product();
        let mut counts: Vec<usize> = vec![0; total_values];
        let strides: Vec<usize> = get_strides(&value_ids);

        for (obs, out) in observations.iter().zip(outputs.iter()) {
            let mut index = 0;
            for (i, k) in obs.iter().chain([*out].iter()).enumerate() {
                let id = value_ids[i].get(k).unwrap();
                index += id * strides[i];
            }

            counts[index] += 1;
        }

        VarSet::Categorical { value_ids, counts }
    }

    fn new_normal(observations: Vec<[f64; T]>, outputs: Vec<usize>) -> Self {
        let num_obs = observations.len();
        let output_ids: BTreeSet<usize> = BTreeSet::from_iter(outputs.clone());
        let num_classes = output_ids.len();

        let mut mean: Vec<[f64; T]> = vec![[0.; T]; num_classes];
        let mut covariances: Vec<[[f64; T]; T]> = vec![[[0.; T]; T]; num_classes];

        for i in 0..num_obs {
            let obs = observations[i];
            let out = outputs[i];

            for j in 0..T {
                mean[out][j] += obs[j];

                // technically we could compute only one triangular half the
                // Cov matrix, since it is symmetrical, by replacing
                // 0..T with j..T, but that was omitted for clarity
                for k in 0..T {
                    covariances[out][j][k] += obs[j] * obs[k];
                }
            }
        }

        for out in 0..num_classes {
            for j in 0..T {
                mean[out][j] /= num_obs as f64;
            }

            for j in 0..T {
                for k in 0..T {
                    covariances[out][j][k] /= num_obs as f64;
                    covariances[out][j][k] -= mean[out][j] * mean[out][k];
                }
            }
        }

        VarSet::Normal {
            mean,
            covariances,
            output_ids,
        }
    }

    fn print(&self) {
        match self {
            VarSet::Normal {
                mean,
                covariances,
                output_ids,
            } => {
                for (i, out) in output_ids.iter().enumerate() {
                    println!("{out}:");

                    let mean_str = mean[i].map(|e| format!("{:+.3}", e)).join(" ");
                    println!("mean = ({})", mean_str);

                    let cov_str = covariances[i]
                        .map(|row| {
                            row.map(|e| format!("{:+.3}", e)).join(" ")
                        })
                        .join("\n");
                    println!("cov = \n[{}]", cov_str.replace("\n", "\n "));
                }
            }
            VarSet::Categorical { value_ids, counts } => {
                let strides: Vec<usize> = get_strides(value_ids);

                fn print_sub(
                    mut sequence: Vec<usize>,
                    strides: &Vec<usize>,
                    value_ids: &Vec<BTreeMap<usize, usize>>,
                    counts: &Vec<usize>,
                ) -> Vec<usize> {
                    let depth = sequence.len();

                    if depth == value_ids.len() {
                        let entry_id = sequence
                            .iter()
                            .zip(strides.iter())
                            .fold(0, |acc, (id, str)| acc + id * str);

                        println!("{}", counts[entry_id]);

                        return sequence;
                    }

                    for (i, (key, _)) in value_ids[depth].iter().enumerate() {
                        let ender = if depth == value_ids.len() - 1 {
                            ": "
                        } else {
                            ", \n"
                        };

                        print!("{}{}{}", "  ".repeat(depth), key, ender);

                        sequence.push(i);
                        sequence = print_sub(sequence, strides, value_ids, counts);
                        sequence.pop();
                    }

                    sequence
                }

                print_sub(vec![], &strides, value_ids, counts);
            }
        }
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

    let outputs: Vec<usize> = index_values!(observations, [5])
        .iter()
        .map(|a| a[0].clone().into())
        .collect();

    let group_1_2 = VarSet::new_normal(index_values!(observations, [0, 1]), outputs.clone());
    let group_3_4 = VarSet::new_categorical(index_values!(observations, [2, 3]), outputs.clone());
    let group_5 = VarSet::new_categorical(index_values!(observations, [4]), outputs.clone());

    // fn aa<const T: usize>(grp: VarSet<T>) {
    //     match grp {
    //         VarSet::Normal { mean, covariances } => {
    //             println!("{:#?}", mean);
    //             println!("{:#?}", covariances);
    //         }
    //         VarSet::Categorical { value_ids, counts } => {
    //             println!("{:#?}", counts);
    //         }
    //     }
    // }

    // group_1_2.print();
    group_1_2.print();
    group_3_4.print();
    group_5.print();

    // let a = gen_expr!(32);

    /*

    P(y_6 | y_1, y_2, y_3, y_4, y_5) =
        = P(y_1, y_2, y_3, y_4, y_5 | y_6) * P(y_6) / P(y_1, y_2, y_3, y_4, y_5)
        = P(y_1, y_2 | y_6) P(y_3, y_4 | y_6) P(y_5 | y_6) P(y_6) / P(y_1, y_2, y_3, y_4, y_5)

     */
}
