# Occupancy demo

Predicts whether a room is occupied from its temperature, humidity, light and CO2 levels. It connects three packages: `stream-etl` computes the features, `typed-nn` learns from them, and `optic-ad` provides the gradients.

## Run it

From the root of the repository:

```sh
sh examples/fetch-occupancy.sh
cabal run occupancy
```

The script needs `curl`, `unzip` and `sha256sum`. It downloads about 330 KB from the UCI Machine Learning Repository and checks it against a known checksum.

## Results

```text
training:   8143 readings, 0 rejected (examples/data/datatraining.txt)
test:       9752 readings, 0 rejected (examples/data/datatest2.txt)

                         training   ------------ test ------------
model                    accuracy   accuracy  precision   recall
most common class           78.8%      79.0%        n/a     0.0%
logistic regression         98.5%      97.5%      92.1%    96.1%
one hidden layer of 16      99.1%      91.6%      74.7%    91.0%
```

**The simpler model is better.** The network with a hidden layer fits the training week more closely but does worse on the next one, which is a sign of overfitting. With seeds 1 to 5, logistic regression scored between 96.7% and 97.5% on the test week, and the network between 90.4% and 93.3%.

The network's settings were not adjusted after seeing these results. Choosing settings by their test score would make that score misleading. Improving the network fairly would need a separate validation set.

## How it works

1. **Parse.** The files have an unnamed row number column, and only some of them put quotes around times. The parser handles both, and checks that dates are real.
2. **Compute features.** Each reading becomes 15 numbers: its 5 measurements, their means over the last 15 readings, and how unusual each one is compared with those readings.
3. **Scale.** The mean and spread of each feature come from the training week only.
4. **Give the data a type.** The pipeline produces arrays whose size is known only at run time. One check turns them into `Vec 15`, and from there the compiler makes sure they fit the network.
5. **Train and test.** The models learn from 4–10 February 2015 and are tested on 11–18 February. The program stops if any test reading is earlier than a training reading.

The dataset has a third file, `datatest.txt`. It isn't used, because it was recorded before the training week.

## Data

Luis Candanedo, *Occupancy Detection*, UCI Machine Learning Repository, 2016. [doi.org/10.24432/C5X01N](https://doi.org/10.24432/C5X01N). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The data isn't included in this repository.
