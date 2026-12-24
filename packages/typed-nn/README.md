# typed-nn

Neural networks whose sizes are checked by the compiler. Gradients come from [`optic-ad`](../optic-ad).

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

A network's type lists every layer size, including the hidden ones. A gradient has the same type as the parameters it belongs to, so using a gradient from a different architecture is also a compile-time error.

| Checked by the compiler | Checked at run time | Not checked |
|---|---|---|
| Layer sizes fit together | Arrays converted to `Vec` or `Mat` have the right length | The arithmetic inside each array operation |
| Inputs, sequences and labels fit the network | Saved models have the expected layer sizes | Whether training converges |
| Gradients match the architecture | Labels are in range | |

Data whose size is known only at run time enters through `someVecs`, which turns that size into a type. `resize` then checks it against the size a network expects.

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

`cabal run typed-nn-train -- spiral` trains this network from the command line. After 100 passes, it reaches 99.3% accuracy on points that weren't used for training. `--help` lists the other options.

## Training with Adam

The step size in plain gradient descent is proportional to the gradient, so one learning rate has to suit every parameter. [Adam](https://arxiv.org/abs/1412.6980), by Diederik Kingma and Jimmy Ba, adapts the step for each parameter. It keeps a decaying average of the gradient, `m`, and of its square, `v`:

```math
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
```

```math
\theta_t = \theta_{t-1} - \alpha \, \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}
```

- **Dividing by the square root of `v`** cancels the scale of the gradient, so each step is roughly limited by the learning rate, `α`. If the gradients keep changing sign, `m` is small compared with `√v` and the steps shrink.
- **Dividing by `1 - βᵗ`** corrects a bias. Both averages start at zero, so without it the early estimates would be too small.

`adam` uses the paper's decay rates: 0.9 for `m` and 0.999 for `v`.

## Attention

In a fully connected network, each input position has its own weights, so something learned about one position doesn't carry over to another. *Attention*, the main part of the transformer in [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) by Ashish Vaswani and others, applies the same weights to every position and decides from the content which positions to combine.

Each position produces three vectors: a *query* (what it is looking for), a *key* (what it can be found by) and a *value* (what it passes on). With one row per position:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d}}\right) V
```

`QKᵀ` scores every query against every key. Softmax turns each row of scores into weights that add up to 1, and the output is a weighted average of the values. Dividing by `√d` matters because dot products of longer vectors tend to be larger, and large scores push softmax into regions where its gradient is very small.

Attention by itself ignores the order of positions, so the model adds a learned vector to each one. The block has two parts, as in the paper: attention, then a small network applied to each position separately. Each part adds its output to its input.

This version is simpler than the paper's:

| | Paper | `typed-nn` |
|---|---|---|
| Attention heads | 8 | 1 |
| Position vectors | Fixed sine and cosine waves | Learned, which the paper found works almost equally well |
| Layer normalization | After each part | None |
| Activation | ReLU | Tanh |

The sequence length and model size are in the type, so a sequence of the wrong length doesn't compile:

```haskell
-- 6 positions with 12 inputs each, 16 numbers per position inside the model,
-- 32 hidden units and 4 classes.
model :: SequenceModel 6 12 16 32 4
model = evalRand initializeSequence (seeded 1)
```

### Example: recall

The model sees five key-value pairs and then one of the keys, and has to answer with its value. `cabal run typed-nn-recall` compares it with a fully connected network of about the same size (2,212 and 2,468 parameters). Accuracy on 2,000 new examples:

| Training examples | Passes | Attention | Fully connected |
|---|---|---|---|
| 2,000 | 10 | 100% | 48.4% |
| 20,000 | 15 | 100% | 58.3% |

Always answering with the most common of the five values is right 49% of the time, so the fully connected network learns nothing useful from 2,000 examples. With 20,000 it is still improving: it can learn the task, but needs far more data.

The attention weights show how the model finds its answer. Among the stored pairs, it looks mostly at the one with the matching key:

```text
what is stored under key 0? answer 0, correct 0
  key 2, value 1   attention   6.3%
  key 0, value 0   attention  52.8%
  key 1, value 2   attention   0.1%
  key 6, value 2   attention   2.0%
  key 4, value 1   attention   0.3%
  the question itself  attention  38.5%
```

## Performance

| Operation | Time |
|---|---|
| 128×128 matrix times vector | 55 μs |
| Gradient of a 2-32-3 network for one example | 8.9 μs |
| Gradient of the attention model above for one sequence | 220 μs |

The array code is plain Haskell loops on one core. A tuned BLAS library would be much faster on large matrices.

To reproduce, run `cabal bench typed-nn`. Measured on an Intel Core Ultra 7 155H under WSL2.

## Limitations

- Examples in a batch are processed one at a time.
- Fully connected networks use one activation function for all hidden layers.
- The attention model has a single block and no masking, and all its sequences must have the same length.
- `train` is for classification with fully connected networks. `descend` trains any other model, given its loss for one example.
- Only fully connected networks can be saved, as text.

## Testing

- Mismatched layers, gradients, inputs, sequences, labels and coercions are rejected. Each kind of mistake has a matching version that is accepted.
- Every parameter's gradient matches finite differences.
- Array operations, attention and Adam match separate versions written directly from their definitions.
- Training from fixed seeds learns exclusive or, and reaches at least 90% accuracy on new spiral points and recall examples.

## Related libraries

- [`hasktorch`](https://github.com/hasktorch/hasktorch) binds to the PyTorch C++ libraries and includes a typed interface. It is the better choice for serious work in Haskell.
- [`grenade`](https://hackage.haskell.org/package/grenade) also describes networks with types, with more kinds of layer.
