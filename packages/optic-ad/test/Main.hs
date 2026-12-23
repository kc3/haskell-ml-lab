module Main (main) where

import Control.Category ((>>>))
import Control.Category qualified as C
import ML.Testkit.Approx
import ML.Testkit.Gradient
import Numeric.AD qualified as AD
import OpticAD
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck hiding (scale)

main :: IO ()
main =
  defaultMain $
    testGroup
      "optic-ad"
      [lawTests, unaryTests, binaryTests, combinatorTests, compositeTests]

-- | A named function, so that generated examples can be printed.
data Named = Named String (Diff Double Double)

instance Show Named where
  show (Named name _) = name

-- | Smooth functions that grow slowly, so that compositions stay finite.
smooth :: Gen Named
smooth =
  elements
    [ Named "sin" sinD
    , Named "cos" cosD
    , Named "tanh" tanhD
    , Named "sigmoid" sigmoid
    , Named "scale 1.5" (scale 1.5)
    , Named "shift 0.3" (shift 0.3)
    , Named "neg" neg
    ]

input :: Gen Double
input = choose (-3, 3)

closeEnough :: Tolerance
closeEnough = Tolerance{relative = 1e-6, absolute = 1e-8}

-- | Two functions give exactly the same outputs and pullbacks.
sameFunction :: Diff Double Double -> Diff Double Double -> Property
sameFunction f g =
  forAll input $ \x -> forAll input $ \d ->
    let observe h = let (y, pull) = runDiff h x in (y, pull d)
     in observe f === observe g

lawTests :: TestTree
lawTests =
  testGroup
    "category laws"
    [ testProperty "left identity" $
        forAll smooth $
          \(Named _ f) -> sameFunction (C.id >>> f) f
    , testProperty "right identity" $
        forAll smooth $
          \(Named _ f) -> sameFunction (f >>> C.id) f
    , testProperty "associativity" $
        forAll ((,,) <$> smooth <*> smooth <*> smooth) $
          \(Named _ f, Named _ g, Named _ h) ->
            sameFunction ((f >>> g) >>> h) (f >>> (g >>> h))
    ]

unaryTests :: TestTree
unaryTests =
  testGroup
    "functions of one number match finite differences"
    [ unary "neg" neg input
    , unary "scale" (scale 2.5) input
    , unary "shift" (shift 2.5) input
    , unary "square" square input
    , unary "exp" expD input
    , unary "log" logD (choose (0.1, 10))
    , unary "sqrt" sqrtD (choose (0.1, 10))
    , unary "sin" sinD input
    , unary "cos" cosD input
    , unary "tanh" tanhD input
    , unary "sigmoid" sigmoid input
    , unary "relu, away from 0" relu (oneof [choose (-3, -0.01), choose (0.01, 3)])
    , testCase "relu has slope 0 at 0" $ gradient relu (0 :: Double) @?= 0
    ]
  where
    unary name f gen =
      testProperty name $
        forAll gen $ \x ->
          approxProperty closeEnough (centralDifference (evaluate f) x) (gradient f x)

binaryTests :: TestTree
binaryTests =
  testGroup
    "functions of two numbers match finite differences"
    [ binary "add" add input
    , binary "sub" sub input
    , binary "mul" mul input
    , binary "divide" divide (oneof [choose (-3, -0.5), choose (0.5, 3)])
    ]
  where
    binary name f second =
      testProperty name $
        forAll input $ \x -> forAll second $ \y ->
          approxListProperty
            closeEnough
            [ centralDifference (\x' -> evaluate f (x', y)) x
            , centralDifference (\y' -> evaluate f (x, y')) y
            ]
            (fromPair (gradient f (x, y)))

fromPair :: (a, a) -> [a]
fromPair (a, b) = [a, b]

combinatorTests :: TestTree
combinatorTests =
  testGroup
    "combinators"
    [ testProperty "dup adds sensitivities" $ \x a b ->
        snd (runDiff dup (x :: Double)) (a, b) === a + b
    , testProperty "par keeps its inputs separate" $ \(x :: Double) (y :: Double) ->
        snd (runDiff (par sinD square) (x, y)) (1, 1)
          === (gradient sinD x, gradient square y)
    , testProperty "exl and exr ignore the other element" $ \(x :: Double) (y :: Double) d ->
        (snd (runDiff exl (x, y)) d, snd (runDiff exr (x, y)) d) === ((d, 0), (0, d))
    , testProperty "a constant has no gradient" $ \x ->
        valueAndGradient (constant 7 :: Diff Double Double) x === (7, 0)
    ]

compositeTests :: TestTree
compositeTests =
  testGroup
    "composite functions"
    [ testProperty "chain rule" $
        forAll ((,,) <$> smooth <*> smooth <*> input) $ \(Named _ f, Named _ g, x) ->
          approxProperty
            closeEnough
            (gradient g (evaluate f x) * gradient f x)
            (gradient (f >>> g) x)
    , testProperty "long chains match finite differences" $
        forAll ((,) <$> resize 8 (listOf1 smooth) <*> input) $ \(fs, x) ->
          let f = foldr1 (>>>) [g | Named _ g <- fs]
           in approxProperty
                Tolerance{relative = 1e-5, absolute = 1e-7}
                (centralDifference (evaluate f) x)
                (gradient f x)
    , testProperty "x * y + sin x matches a hand-derived gradient" $
        forAll ((,) <$> input <*> input) $ \(x, y) ->
          approxListProperty
            closeEnough
            [y + cos x, x]
            (fromPair (gradient (fanout mul (exl >>> sinD) >>> add) (x, y)))
    , testProperty "logistic loss matches the ad package" $
        forAll ((,) <$> input <*> input) $ \(w, b) ->
          approxListProperty
            closeEnough
            (AD.grad logisticLoss [w, b])
            (fromPair (gradient logisticLossD (w, b)))
    ]

-- | The loss of a logistic classifier on a positive example at 1.7, given its
-- weight and bias.
logisticLoss :: (Floating a) => [a] -> a
logisticLoss parameters = negate (log (1 / (1 + exp (negate score))))
  where
    score = sum (zipWith (*) [1.7, 1] parameters)

logisticLossD :: Diff (Double, Double) Double
logisticLossD = par (scale 1.7) C.id >>> add >>> sigmoid >>> logD >>> neg
