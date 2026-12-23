# ml-testkit

Helpers for testing numeric, random and strongly typed code. The libraries here don't depend on it; only their tests and benchmarks do.

| Module | Contents |
|---|---|
| `ML.Testkit.Approx` | Comparison with relative and absolute tolerances |
| `ML.Testkit.Gradient` | Checking gradients against finite differences |
| `ML.Testkit.Statistics` | Assertions scaled by standard error |
| `ML.Testkit.Types` | Checking that GHC rejects an expression |

## Testing that code doesn't compile

Rejected expressions go in a module compiled with `-fdefer-type-errors`, which turns type errors into exceptions. The tests then check for the exception:

```haskell
testCase "different sizes are rejected" $
  assertIllTyped "Couldn't match type" sizesDiffer

testCase "equal sizes are accepted" $
  assertWellTyped sizesMatch
```

The second test matters. Without it, the first could pass because of an unrelated mistake. See [`IllTyped.hs`](test/IllTyped.hs) for the expressions and the compiler options they need.

## Limitations

- Finite differences are unreliable near points where a function isn't smooth.
- A deferred type error is found only if evaluating the expression reaches it.

## Related work

[`should-not-typecheck`](https://hackage.haskell.org/package/should-not-typecheck) uses the same technique. This version also checks what the error message says.

## Would Python be better here?

`numpy.testing` and PyTorch's `gradcheck` cover the numeric helpers well. Testing that a program is rejected before it runs only makes sense with a type checker; the closest Python equivalent is testing the output of `mypy`.
