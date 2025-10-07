use core::panic;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    f64::consts::TAU,
    fmt::Display,
    fs,
    ops::Range,
    str::FromStr,
    vec,
};

use nalgebra::{
    ArrayStorage, Const, DVector, DimMin, Matrix, SMatrix, SVector, SquareMatrix, ToTypenum,
};

#[derive(Clone, Copy)]
enum ObsValue {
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

#[derive(Clone)]
enum ObsType {
    Numerical,
    Categorical(HashMap<String, usize>),
}

impl ObsType {
    fn make_categorical<const T: usize>(values: [&str; T]) -> ObsType {
        let mut map = HashMap::new();
        for (i, val) in values.iter().enumerate() {
            map.insert(val.to_string(), i);
        }

        Self::Categorical(map)
    }

    fn make_categorical_range(values: Range<usize>) -> ObsType {
        let mut map = HashMap::new();
        for (i, val) in values.enumerate() {
            map.insert(val.to_string(), i);
        }

        Self::Categorical(map)
    }
}

impl ObsType {
    fn parse(&self, s: &str) -> Result<ObsValue, Box<dyn std::error::Error>> {
        match self {
            ObsType::Numerical => Ok(ObsValue::Numerical(s.parse()?)),
            ObsType::Categorical(map) => Ok(ObsValue::Categorical(
                *map.get(s).ok_or("Invalid categorical value")?,
            )),
        }
    }

    fn parse_list(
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

#[derive(Clone, Debug, PartialEq)]
enum Category {
    N = 0,
    P = 1,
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
        val as usize
    }
}

pub enum VarSet<const T: usize>
where
    Const<T>: ToTypenum + DimMin<Const<T>, Output = Const<T>>,
{
    Normal {
        indices: [usize; T],
        mean: Vec<SVector<f64, T>>,
        covariances: Vec<SquareMatrix<f64, Const<T>, ArrayStorage<f64, T, T>>>,
        cov_inv: Vec<SMatrix<f64, T, T>>,
        cov_det: Vec<f64>,
        output_ids: BTreeSet<usize>,
    },
    Categorical {
        indices: [usize; T],
        value_ids: Vec<BTreeMap<usize, usize>>,
        counts: Vec<usize>,
        output_counts: Vec<usize>,
    },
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

impl<const T: usize> VarSet<T>
where
    Const<T>: ToTypenum + DimMin<Const<T>, Output = Const<T>>,
{
    fn filter_observations(
        observations: &[Vec<ObsValue>],
        indices: &[usize; T],
    ) -> Vec<[ObsValue; T]> {
        observations
            .iter()
            .map(|obs| Self::filter_observation(obs, indices))
            .collect()
    }

    fn filter_observation(obs: &Vec<ObsValue>, indices: &[usize; T]) -> [ObsValue; T] {
        indices.map(|i| obs[i])
    }

    fn calculate_id(
        value_ids: &Vec<BTreeMap<usize, usize>>,
        obs: &[ObsValue; T],
        out: &usize,
    ) -> usize {
        let strides: Vec<usize> = get_strides(&value_ids);

        let mut index = 0;
        for (i, k) in obs
            .iter()
            .chain([ObsValue::Categorical(*out)].iter())
            .enumerate()
        {
            let k: usize = (*k).into();
            let id = *value_ids[i].get(&k).unwrap();
            index += id * strides[i];
        }
        index
    }

    fn new_normal(
        indices: [usize; T],
        observations: &[Vec<ObsValue>],
        outputs: Vec<usize>,
    ) -> Self {
        let num_obs = observations.len();
        let output_ids: BTreeSet<usize> = BTreeSet::from_iter(outputs.clone());
        let num_classes = output_ids.len();

        let mut mean: Vec<SVector<f64, T>> = vec![SVector::zeros(); num_classes];
        let mut covariances: Vec<SMatrix<f64, T, T>> = vec![SMatrix::zeros(); num_classes];
        let mut output_counts: Vec<usize> = vec![0; output_ids.len()];

        let observations = VarSet::filter_observations(observations, &indices);

        for i in 0..num_obs {
            let obs = observations[i];
            let out = outputs[i];

            output_counts[out] += 1;
            for j in 0..T {
                mean[out][j] += f64::from(obs[j]);

                // technically we could compute only one triangular half the
                // Cov matrix, since it is symmetrical, by replacing
                // 0..T with j..T, but that was omitted for clarity
                for k in 0..T {
                    covariances[out][(j, k)] += f64::from(obs[j]) * f64::from(obs[k]);
                }
            }
        }

        for out in 0..num_classes {
            for j in 0..T {
                mean[out][j] /= output_counts[out] as f64;
            }

            for j in 0..T {
                for k in 0..T {
                    covariances[out][(j, k)] /= output_counts[out] as f64;
                    covariances[out][(j, k)] -= mean[out][j] * mean[out][k];
                }
            }
        }

        let cov_det: Vec<_> = covariances
            .iter()
            .map(|mat| Matrix::determinant(mat))
            .collect();

        if cov_det.iter().any(|f| *f == 0.) {
            panic!("Matrix not invertible");
        }

        let cov_inv = covariances
            .iter()
            .map(|mat| mat.try_inverse().unwrap())
            .collect();

        VarSet::Normal {
            indices,
            mean,
            covariances,
            cov_inv,
            cov_det,
            output_ids,
        }
    }

    fn new_categorical(
        indices: [usize; T],
        observations: &[Vec<ObsValue>],
        outputs: Vec<usize>,
    ) -> Self {
        let mut value_ids: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(T + 1);
        for _ in 0..T + 1 {
            value_ids.push(BTreeMap::new());
        }

        let observations = VarSet::filter_observations(observations, &indices);

        for (obs, out) in observations.iter().zip(outputs.iter()) {
            for (i, v) in obs
                .iter()
                .chain([ObsValue::Categorical(*out)].iter())
                .enumerate()
            {
                if let ObsValue::Categorical(cat) = *v {
                    value_ids[i].insert(cat, 0);
                } else {
                    panic!("Invalid observation value");
                }
            }
        }

        for i in 0..T + 1 {
            for (j, (_, value)) in value_ids[i].iter_mut().enumerate() {
                *value = j;
            }
        }

        let total_values: usize = value_ids.iter().map(BTreeMap::len).product();
        let mut counts: Vec<usize> = vec![0; total_values];
        let mut output_counts: Vec<usize> = vec![0; value_ids.last().unwrap().len()];

        for (obs, out) in observations.iter().zip(outputs.iter()) {
            let index = Self::calculate_id(&value_ids, obs, out);
            counts[index] += 1;
            output_counts[*out] += 1;
        }

        VarSet::Categorical {
            indices,
            value_ids,
            counts,
            output_counts,
        }
    }

    fn prob(&self, observation: &Vec<ObsValue>) -> DVector<f64> {
        match self {
            VarSet::Normal {
                indices,
                mean,
                covariances: _,
                cov_det,
                cov_inv,
                output_ids,
            } => {
                let obs = Self::filter_observation(&observation, indices);
                let obs_vec = obs
                    .iter()
                    .map(|v| match v {
                        ObsValue::Numerical(val) => *val,
                        ObsValue::Categorical(_) => {
                            panic!("Cannot use Categorical variable for normal set")
                        }
                    })
                    .collect();
                let obs_vec = SVector::<_, T>::from_vec(obs_vec);

                let mut probs: DVector<f64> = DVector::zeros(output_ids.len());

                let k = indices.len();

                for i in 0..output_ids.len() {
                    let res_vec = obs_vec - mean[i];

                    let denominator = (TAU.powi(k as i32) * cov_det[i]).sqrt();
                    let numerator = *(-0.5 * res_vec.transpose() * cov_inv[i] * res_vec)
                        .exp()
                        .as_scalar();

                    let cond_prob = numerator / denominator;

                    probs[i] = cond_prob as f64;
                }

                probs
            }
            VarSet::Categorical {
                indices,
                value_ids,
                counts,
                output_counts,
            } => {
                let obs = Self::filter_observation(&observation, indices);
                let output_ids = value_ids.last().unwrap();

                let mut probs: DVector<f64> = DVector::zeros(output_ids.len());

                for i in 0..output_ids.len() {
                    let output_count = output_counts[i];

                    let index = Self::calculate_id(&value_ids, &obs, &i);
                    let count = counts[index];
                    let cond_prob = count as f64 / output_count as f64;

                    probs[i] = cond_prob as f64;
                }

                probs
            }
        }
    }

    fn print(&self) {
        match self {
            VarSet::Normal {
                indices,
                mean,
                covariances,
                cov_det: _,
                cov_inv: _,
                output_ids,
            } => {
                println!("Category {:?}\n", { indices });
                for (i, out) in output_ids.iter().enumerate() {
                    println!("{out}:");

                    println!("mean = {:.3}", mean[i]);
                    println!("cov = {:.3}", covariances[i]);
                }
                println!();
            }
            VarSet::Categorical {
                indices,
                value_ids,
                counts,
                output_counts: _,
            } => {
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
                            " \n"
                        };

                        print!("{}{}{}", "  ".repeat(depth), key, ender);

                        sequence.push(i);
                        sequence = print_sub(sequence, strides, value_ids, counts);
                        sequence.pop();
                    }

                    sequence
                }

                println!("Category {:?}\n", { indices });
                print_sub(vec![], &strides, value_ids, counts);
                println!();
            }
        }
    }
}

fn main() {
    let file_path = "in.txt";
    let file_str = fs::read_to_string(file_path).expect("Could not read file");
    let mut observations = vec![];

    let obs_format = vec![
        ObsType::Numerical,
        ObsType::Numerical,
        ObsType::make_categorical_range(0..2),
        ObsType::make_categorical_range(0..2),
        ObsType::make_categorical_range(0..2),
        ObsType::make_categorical(["N", "P"]),
    ];

    for line in file_str.lines().map(str::trim) {
        let obs =
            ObsType::parse_list(line, &obs_format).expect(&format!("Could not parse line {line}"));
        observations.push(obs);
    }

    // for obs in observations.iter() {
    //     println!(
    //         "{} {} {} {} {} {}",
    //         obs[0], obs[1], obs[2], obs[3], obs[4], obs[5]
    //     );
    // }

    let split = 6;

    let train_set = &observations[..split];
    let test_set = &observations[split..];

    let outputs: Vec<usize> = VarSet::filter_observations(&observations, &[5])
        .iter()
        .map(|e| e[0].into())
        .collect();

    let group_1_2 = VarSet::<2>::new_normal([0, 1], train_set, outputs.clone());
    let group_3_4 = VarSet::new_categorical([2, 3], train_set, outputs.clone());
    let group_5 = VarSet::new_categorical([4], train_set, outputs.clone());

    let output_counts = if let VarSet::Categorical { output_counts, .. } =
        VarSet::new_categorical([], train_set, outputs.clone())
    {
        output_counts
    } else {
        unreachable!()
    };

    let prob_out: Vec<_> = output_counts
        .iter()
        .map(|c| *c as f64 / train_set.len() as f64)
        .collect();

    let prob_out = DVector::from_vec(prob_out);

    group_1_2.print();
    group_3_4.print();
    group_5.print();

    for test_obs in test_set.iter() {
        let out_value: usize = test_obs[5].into();

        let prob_1_2 = group_1_2.prob(test_obs);
        let prob_3_4 = group_3_4.prob(test_obs);
        let prob_5 = group_5.prob(test_obs);

        let prob_posterior = prob_1_2
            .component_mul(&prob_3_4)
            .component_mul(&prob_5)
            .component_mul(&prob_out);

        print!("P(y_1, y_2 | y_6): {:.3}", prob_1_2.transpose());
        print!("P(y_3, y_4 | y_6): {:.3}", prob_3_4.transpose());
        print!("P(y_5 | y_6): {:.3}", prob_5.transpose());
        print!("P(y_6): {:.3}", prob_out.transpose());
        print!("P(y_6 | y_1..5): {:.3}", prob_posterior.transpose());

        // p.s.: I did not write this fold; it was scooped from https://stackoverflow.com/a/57963733
        // (necessary because f32, f64 do not impl Ord)
        let selection = prob_posterior
            .iter()
            .enumerate()
            .fold((0, prob_posterior[0]), |(idx_max, val_max), (idx, val)| {
                if &val_max > val {
                    (idx_max, val_max)
                } else {
                    (idx, *val)
                }
            })
            .0;

        println!(
            "Guess: {} | Truth: {} ~ {}",
            selection,
            out_value,
            if selection == out_value { "✓" } else { "X" }
        );

        println!("---------");
    }

    /*

    P(y_6 | y_1, y_2, y_3, y_4, y_5) =
        = P(y_1, y_2, y_3, y_4, y_5 | y_6) * P(y_6) / P(y_1, y_2, y_3, y_4, y_5)
        = P(y_1, y_2 | y_6) P(y_3, y_4 | y_6) P(y_5 | y_6) P(y_6) / P(y_1, y_2, y_3, y_4, y_5)
     */
}
