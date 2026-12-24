# typed-nn

Neural networks whose layer sizes are checked by the compiler. Gradients come from [`optic-ad`](../optic-ad).

## The idea

In most frameworks, connecting two layers of different sizes fails only when that line runs. Here the sizes are part of the type, so the program doesn't compile:

```haskell
layer1 :: Dense 2 32
layer2 :: Dense 16 3

broken = layer1 :& layer2 :& Output
```

```text
• Couldn't match type ‘16’ with ‘32’
  Expected: Dense 32 3
    Actual: Dense 16 3
```

A network's type lists every layer size, including the hidden ones. A gradient has the same type as the parameters it belongs to, so applying a gradient from a different architecture is also a compile-time error.

## Example

```haskell
{-# LANGUAGE DataKinds #-}

import ML.Core.RNG (evalRand, seeded)
import TypedNN
import TypedNN.Datasets (spiral)

-- 2 inputs, a hidden layer of 32, and 3 classes.
model :: Model '[2, 32, 3]
model = evalRand (initialize Tanh) (seeded 1)

-- An endless list with one element per pass over the data.
history :: [Progress '[2, 32, 3]]
history = train (Config (adam 0.01) 32) examples (seeded 3) model
  where
    examples = evalRand (spiral 100) (seeded 2)

-- trained (history !! 99) is the model after 100 passes.
```

There is also a command-line trainer:

```text
$ cabal run typed-nn-train -- spiral
epoch   loss     training  test
    1   0.9463    53.3%     51.3%
   10   0.7038    57.7%     54.7%
   20   0.5496    73.3%     72.3%
  ...
  100   0.0647    99.7%     99.3%
```

Test accuracy is measured on points generated separately from the training data. With seeds 1 to 6, it ended between 98.3% and 99.3%. Use `--save FILE` to keep the model, and `--help` for other options.

## Attention

`TypedNN.Attention` has a single-head attention block, the building block of transformers. The sequence length and the size of the model are in its type:

```haskell
-- 6 positions with 12 inputs each, 16 numbers per position inside the model,
-- 32 hidden units and 4 classes.
model :: SequenceModel 6 12 16 32 4
model = evalRand initializeSequence (seeded 1)
```

Passing it a sequence of another length, or using attention weights from a model of another size, doesn't compile.

The example task is recall. The model sees five key-value pairs and then one of the keys, and has to answer with its value. It is compared with a fully connected network that has slightly more parameters and gets the same examples:

```text
$ cabal run typed-nn-recall
parameters: attention 2212, fully connected 2468

         attention           fully connected
epoch   training    test    training    test
    1     53.9%   51.0%      49.8%   46.8%
    2     88.3%   87.1%      52.9%   48.0%
    4    100.0%  100.0%      53.4%   48.4%
  ...
   10    100.0%  100.0%      54.0%   48.4%

what is stored under key 0? answer 0, correct 0
  key 2, value 1   attention   6.3%
  key 0, value 0   attention  52.8%
  key 1, value 2   attention   0.1%
  key 6, value 2   attention   2.0%
  key 4, value 1   attention   0.3%
  the question itself  attention  38.5%
```

The attention weights show how it works: among the stored pairs, the model looks mostly at the one with the matching key. Seeds 1 to 4 all reached 100% on 2,000 new examples.

The fully connected network does no better than always answering with the most common of the five values, which is right 49% of the time. It isn't unable to learn the task, but it needs much more data. With 20,000 examples it reached 58.3% after 15 passes and was still improving, while attention got every test example right after the first pass (`--examples 20000 --epochs 15`, which takes a minute or two).

## What the types check

| Checked by the compiler | Checked at run time | Not checked |
|---|---|---|
| Layer sizes fit together | Arrays converted to `Vec` or `Mat` have the right length | The arithmetic inside each kernel |
| Inputs, sequences and labels fit the network | Saved models have the expected layer sizes | Whether training converges |
| Gradients match the architecture | Labels are in range | |

Data whose size is known only when the program runs can enter through `someVecs`, which turns that size into a type. `resize` then checks it against the size a network expects.

The numeric kernels are ordinary array code in one module, `TypedNN.Tensor`. Tests compare them with simple list versions.

## Performance

| Operation | Time |
|---|---|
| 128×128 matrix times vector | 56 μs |
| Output of a 2-32-3 network for one example | 1.7 μs |
| Gradient of a 2-32-3 network for one example | 9.4 μs |
| Gradient for a batch of 32 | 238 μs |
| Output of the attention model above for one sequence | 63 μs |
| Gradient of the attention model above for one sequence | 220 μs |

Measured on an Intel Core Ultra 7 155H under WSL2 with GHC 9.6.7 and `-O1`. To reproduce: `cabal bench typed-nn`.

The kernels are plain Haskell loops on one core. A tuned BLAS library would be much faster on large matrices.

## Limitations

- Fully connected networks use one activation function for all hidden layers.
- The attention model has one head and one block, without masking or normalization. Every sequence must have the same length.
- Examples in a batch are processed one at a time.
- `train` is for classification with fully connected networks. `descend` trains any other model, given its loss for one example.
- Models are saved as text, which is simple and exact but large. Only fully connected networks can be saved.

## Testing

- Mismatched layers, gradients, inputs, labels and coercions are rejected. Each kind of mistake has a matching version that is accepted.
- Every parameter's gradient matches finite differences, for several architectures and for the attention model.
- Attention matches a version written with lists, directly from its definition.
- Adam matches a separate implementation written directly from its formula.
- Training from fixed seeds learns exclusive or, and reaches at least 90% accuracy on unseen spiral points and recall examples.

## Related work

- [`hasktorch`](https://github.com/hasktorch/hasktorch) binds to the PyTorch C++ libraries and includes a typed interface. It is the better choice for serious work in Haskell.
- [`grenade`](https://hackage.haskell.org/package/grenade) also describes networks with types, with more kinds of layer.
- [`backprop`](https://hackage.haskell.org/package/backprop) can differentiate typed networks written with other array libraries.

This package differs in using a small, readable differentiation engine from the same repository.

## Would Python be better here?

For training real models, yes. PyTorch has GPU support, tuned kernels and pretrained models. Python tools such as `jaxtyping` can check array shapes too, but generally while the program runs. Haskell's advantage is that size errors are found before anything runs.
