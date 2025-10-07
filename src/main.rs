use std::{fs, vec};

use nalgebra::DVector;

use crate::obs::*;
use crate::var::*;

mod obs;
mod var;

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

    let split = 6;

    let train_set = &observations[..split];
    let test_set = &observations[split..];

    let outputs: Vec<usize> = ObsValue::as_int(&ObsValue::filter_dataset(&observations, &[5]));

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
