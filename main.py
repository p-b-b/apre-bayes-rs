import numpy as np


class Feature:
    def parse_value(self, value):
        return value

    def make_array(self, values):
        pass


class FloatFeature(Feature):
    def make_array(self, values):
        return np.array(values)


class IntFeature(Feature):
    def make_array(self, values):
        return np.array(values, dtype=np.int32)


class CategoryFeature(IntFeature):
    def __init__(self, categories):
        super().__init__()
        self.categories = categories

    def parse_value(self, value):
        return self.categories[value]


def main():
    with open("in.txt", encoding="utf-8") as f:
        features = []
        feature_defs = []
        lines = f.readlines()
        line_iter = iter(lines)
        while line_iter:
            line = next(line_iter).strip()
            if not line:
                continue

            if line == "-":
                break

            feat_type = line[0]
            match feat_type:
                case "f":
                    feature_defs.append(FloatFeature())
                case "i":
                    feature_defs.append(IntFeature())
                case "c":
                    categories = line[2:].split(" ")
                    feature_defs.append(
                        CategoryFeature({c: i for i, c in enumerate(categories)})
                    )

        while line_iter:
            line = next(line_iter).strip()

            x_feats = line.split(" ")
            for i, feat in enumerate(x_feats):
                features[i].append(feat)

        features = [np.array(feat) for feat in features]

    print(features)


if __name__ == "__main__":
    main()
