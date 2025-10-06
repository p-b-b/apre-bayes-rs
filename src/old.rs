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

use std::{fs, marker::PhantomData, str::FromStr};

use crate::sealed::Sealed;

enum Feature<T> {
    Int,
    Float,
    Category,
    _Ty(PhantomData<T>),
}

impl<T> Feature<T> {
    fn parse_value(self, value: &str) -> u32 {
        match self {
            Feature::Int => str::parse(value),
            Feature::Float => str::parse(value),
            Feature::Category => str::parse(value),
            _ => unreachable!(),
        }
        .expect("Could not parse value")
    }
}

enum Category {
    N,
    P,
}

impl FromStr for Category {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "N" => Ok(Category::N),
            "P" => Ok(Category::P),
            _ => Err(()),
        }
    }
}

type Observation = (f32, f32, u32, u32, u32, Category);

// trait FromIter: Sized + Sealed {
//     fn from_iter<I>(iter: &mut I) -> Result<Self, String>
//     where
//         I: Iterator<Item = &'static str>;
// }

// impl<T> FromIter for T
// where
//     T: FromStr,
//     T::Err: ToString,
// {
//     fn from_iter<I>(iter: &mut I) -> Result<Self, String>
//     where
//         I: Iterator<Item = &'static str>,
//     {
//         let value = iter.next().ok_or("Not enough elements")?;
//         value.parse::<T>().or_else(|v| Err(v.to_string()))
//     }
// }

// impl<Head, Tail> FromIter for (Head, Tail)
// where
//     Head: FromIter,
//     Tail: FromIter,
// {
//     fn from_iter<I>(iter: &mut I) -> Result<Self, String>
//     where
//         I: Iterator<Item = &'static str>,
//     {
//         Ok((Head::from_iter(iter)?, Tail::from_iter(iter)?))
//     }
// }

mod sealed {
    pub trait Sealed {}
}

trait FromIter: Sized + Sealed {
    fn from_iter<I>(iter: &mut I) -> Result<Self, String>
    where
        I: Iterator<Item = &'static str>;
}

// Marker trait for types that can be part of a tuple parsing chain
pub trait TupleElement: sealed::Sealed + FromIter {}

// Base case: unit type terminates the recursion
impl sealed::Sealed for () {}
impl TupleElement for () {}

impl FromIter for () {
    fn from_iter<I>(iter: &mut I) -> Result<Self, String>
    where
        I: Iterator<Item = &'static str>,
    {
        Ok(())
    }
}

// Recursive case: (Head, Tail) where Tail is a tuple
impl<Head, Tail> sealed::Sealed for (Head, Tail)
where
    Head: FromIter,
    Tail: TupleElement,
{
}

impl<Head, Tail> TupleElement for (Head, Tail)
where
    Head: FromIter,
    Tail: TupleElement,
{
}

impl<Head, Tail> FromIter for (Head, Tail)
where
    Head: FromIter,
    Tail: TupleElement,
{
    fn from_iter<I>(iter: &mut I) -> Result<Self, String>
    where
        I: Iterator<Item = &'static str>,
    {
        Ok((Head::from_iter(iter)?, Tail::from_iter(iter)?))
    }
}

fn main() {
    println!("Hello, world!");
    let file_path = "in.txt";
    let file_str = fs::read_to_string(file_path).expect("Could not read file");
    let observations = vec![];

    for line in file_str.lines().map(str::trim) {
        let parts = line.split_whitespace();

        let obs = Observation;
        observations.push();
    }
}
