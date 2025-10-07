use core::panic;
use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::TAU,
    vec,
};

use nalgebra::{ArrayStorage, Const, DVector, DimMin, SMatrix, SVector, SquareMatrix, ToTypenum};

use crate::obs::*;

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

impl<const T: usize> VarSet<T>
where
    Const<T>: ToTypenum + DimMin<Const<T>, Output = Const<T>>,
{
    pub(crate) fn calculate_id(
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

    pub(crate) fn new_normal(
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

        let observations = ObsValue::filter_dataset(observations, &indices);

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
            let n = output_counts[out] as f64;

            for j in 0..T {
                mean[out][j] /= n;
            }

            for j in 0..T {
                for k in 0..T {
                    covariances[out][(j, k)] =
                        (covariances[out][(j, k)] - mean[out][j] * mean[out][k] * n) / (n - 1.);
                }
            }
        }

        let cov_det: Vec<_> = covariances.iter().map(|mat| mat.determinant()).collect();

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

    pub(crate) fn new_categorical(
        indices: [usize; T],
        observations: &[Vec<ObsValue>],
        outputs: Vec<usize>,
    ) -> Self {
        let mut value_ids: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(T + 1);
        for _ in 0..T + 1 {
            value_ids.push(BTreeMap::new());
        }

        let observations = ObsValue::filter_dataset(observations, &indices);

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

    pub(crate) fn prob(&self, observation: &Vec<ObsValue>) -> DVector<f64> {
        match self {
            VarSet::Normal {
                indices,
                mean,
                covariances: _,
                cov_det,
                cov_inv,
                output_ids,
            } => {
                let obs = ObsValue::filter_obs(&observation, indices);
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
                let obs = ObsValue::filter_obs(&observation, indices);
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

    pub(crate) fn print(&self) {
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

                pub(crate) fn print_sub(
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
