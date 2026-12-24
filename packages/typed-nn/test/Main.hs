{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE GADTs #-}

module Main (main) where

import Control.Category ((>>>))
import Data.List (transpose)
import Data.Maybe (fromJust, isNothing)
import Data.Vector qualified as V
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import IllTyped
import ML.Core.RNG (evalRand, seeded)
import ML.Testkit.Approx
import ML.Testkit.Gradient
import ML.Testkit.Types
import OpticAD (Diff (..), evaluate, gradient, zero)
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck hiding (Small, label, resize)
import TypedNN
import TypedNN.Datasets

main :: IO ()
main =
  defaultMain $
    testGroup
      "typed-nn"
      [ typeTests
      , tensorTests
      , gradientTests
      , optimizerTests
      , serializeTests
      , trainingTests
      , attentionTests
      ]

typeTests :: TestTree
typeTests =
  testGroup
    "type errors"
    [ rejected "layers of different sizes" layersDiffer
    , accepted "layers of matching sizes" layersMatch
    , rejected "a gradient from another architecture" wrongArchitecture
    , accepted "a gradient from the same architecture" rightArchitecture
    , rejected "an input of the wrong size" wrongInput
    , accepted "an input of the right size" rightInput
    , rejected "a label from another set of classes" (wrongLabel (fromJust (label 0)))
    , accepted "a label from the right set of classes" (rightLabel (fromJust (label 0)))
    , rejected "a sequence of the wrong length" wrongLength
    , accepted "a sequence of the right length" rightLength
    , rejected "attention of another size" wrongAttention
    , accepted "attention of the right size" rightAttention
    , rejected "coercing a vector to another size" coercedVector
    , rejected "coercing a matrix to another shape" coercedMatrix
    , accepted "coercing a vector to its own size" unchangedVector
    ]
  where
    rejected name = testCase ("rejects " <> name) . assertIllTyped "Couldn't match type"
    accepted name = testCase ("accepts " <> name) . assertWellTyped

exact :: Tolerance
exact = Tolerance{relative = 1e-12, absolute = 1e-12}

numbers :: Int -> Gen [Double]
numbers n = vectorOf n (choose (-2, 2))

genVec :: forall n. (KnownNat n) => Gen (Vec n)
genVec = fromJust . vec . S.fromList <$> numbers (dimension @n)

genMat :: forall r c. (KnownNat r, KnownNat c) => Gen (Mat r c)
genMat = fromJust . mat . S.fromList <$> numbers (dimension @r * dimension @c)

elements' :: Vec n -> [Double]
elements' = S.toList . toVector

tensorTests :: TestTree
tensorTests =
  testGroup
    "tensors"
    [ products @1 @1
    , products @3 @5
    , products @5 @2
    , testCase "construction checks sizes" $ do
        isNothing (vec @3 (S.fromList [1, 2])) @?= True
        isNothing (mat @2 @2 (S.fromList [1, 2, 3])) @?= True
        isNothing (label @3 3) @?= True
        isNothing (label @3 (-1)) @?= True
    , testCase "largest prefers the first of equal elements" $
        labelIndex (largest (fromJust (vec @4 (S.fromList [1, 5, 5, 2])))) @?= 1
    , testCase "oneHot" $
        elements' (oneHot (fromJust (label @3 1))) @?= [0, 1, 0]
    , testCase "arrays of one size get a type at run time" $
        case someVecs [S.fromList [1, 2, 3], S.fromList [4, 5, 6]] of
          Just (SomeVecs vectors) -> do
            fmap (map elements') (traverse (resize @_ @3) vectors)
              @?= Just [[1, 2, 3], [4, 5, 6]]
            fmap (map elements') (traverse (resize @_ @2) vectors) @?= Nothing
          Nothing -> assertFailure "expected vectors"
    , testCase "arrays of different sizes are refused" $
        case someVecs [S.fromList [1, 2, 3], S.fromList [4, 5]] of
          Just _ -> assertFailure "expected a refusal"
          Nothing -> pure ()
    ]

products :: forall r c. (KnownNat r, KnownNat c) => TestTree
products =
  testProperty (show rows <> "x" <> show columns <> " products match list versions") $
    forAll (genMat @r @c) $ \m -> forAll genVec $ \x -> forAll genVec $ \y ->
      let table = chunks columns (S.toList (matElements m))
          times t v = [sum (zipWith (*) row v) | row <- t]
       in conjoin
            [ approxListProperty exact (times table (elements' x)) (elements' (matVec m x))
            , approxListProperty
                exact
                (times (transpose table) (elements' y))
                (elements' (transposedMatVec m y))
            , approxListProperty
                exact
                (concat [times table row | row <- table])
                (S.toList (matElements (matMul m (transposeMat m))))
            , S.toList (matElements (outer y x :: Mat r c))
                === [a * b | a <- elements' y, b <- elements' x]
            ]
  where
    rows = dimension @r
    columns = dimension @c

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (now, later) = splitAt n xs in now : chunks n later

closeEnough :: Tolerance
closeEnough = Tolerance{relative = 1e-5, absolute = 1e-8}

gradientTests :: TestTree
gradientTests =
  testGroup
    "gradients match finite differences"
    [ network @'[3, 2] "no hidden layer" Tanh
    , network @'[2, 4, 3] "one hidden layer, tanh" Tanh
    , network @'[2, 4, 3] "one hidden layer, sigmoid" Sigmoid
    , network @'[3, 4, 2, 5] "two hidden layers" Tanh
    , testProperty "with respect to the input" $
        forAll (genParams @'[3, 4, 2]) $ \p -> forAll genVec $ \x ->
          vecGradient (Diff (\v -> ((p, v), snd)) >>> forward Tanh >>> loss) x
    , testProperty "relu, away from 0" $
        forAll (vectorOf 4 (oneof [choose (-2, -0.01), choose (0.01, 2)])) $ \xs ->
          vecGradient (activate Relu >>> squaredError target) (toVec xs)
    , testProperty "squared error"
        $ forAll genVec
        $ vecGradient (squaredError target)
    , testCase "cross-entropy is finite for extreme scores" $ do
        let extreme = toVec [1000, 0, 0, 0]
        evaluate (softmaxCrossEntropy (fromJust (label 1))) extreme @?= 1000
        elements' (gradient (softmaxCrossEntropy (fromJust (label 1))) extreme)
          @?= [1, -1, 0, 0]
    ]
  where
    target = toVec [0.5, -1, 2, 0]
    loss = softmaxCrossEntropy (fromJust (label 1))
    toVec = fromJust . vec @4 . S.fromList
    vecGradient :: (KnownNat n) => Diff (Vec n) Double -> Vec n -> Property
    vecGradient f x =
      checkGradient
        closeEnough
        (evaluate f . fromJust . vec . S.fromList)
        (elements' . gradient f . fromJust . vec . S.fromList)
        (elements' x)

parameterCount :: forall sizes. (KnownArch sizes) => Int
parameterCount = sum (zipWith (\i o -> i * o + o) sizes (drop 1 sizes))
  where
    sizes = layerSizes @sizes

genParams :: forall sizes. (KnownArch sizes) => Gen (Params sizes)
genParams = fromJust . unflatten . S.fromList <$> numbers (parameterCount @sizes)

-- | Check every parameter's gradient for the mean loss over two examples.
network
  :: forall sizes
   . (KnownArch sizes, KnownNat (Input sizes))
  => String
  -> Activation
  -> TestTree
network name act =
  testProperty name $
    forAll (genParams @sizes) $ \p ->
      forAll ((,) <$> genVec <*> genVec) $ \(x1, x2) ->
        let examples = V.fromList [(x1, fromJust (label 0)), (x2, fromJust (label 1))]
            run = lossAndGradient . Model act . fromJust . unflatten @(Params sizes) . S.fromList
         in checkGradient
              closeEnough
              (\ps -> fst (run ps examples))
              (\ps -> S.toList (flatten (snd (run ps examples))))
              (S.toList (flatten p))

optimizerTests :: TestTree
optimizerTests =
  testGroup
    "optimizers"
    [ testCase "gradient descent" $
        close [0.9, 0.8] (trajectory (SGD 0.1 0) [1, 1])
    , testCase "momentum" $
        close [0.9, 0.71] (trajectory (SGD 0.1 0.9) [1, 1])
    , testProperty "Adam's first step has the size of the learning rate" $
        forAll (oneof [choose (-100, -0.1), choose (0.1, 100)]) $ \g ->
          approxListProperty
            Tolerance{relative = 1e-6, absolute = 0}
            [1 - 0.1 * signum g]
            (trajectory (adam 0.1) [g])
    , testCase "Adam follows its published formula" $
        close (referenceAdam [1, -2, 0.5]) (trajectory (adam 0.1) [1, -2, 0.5])
    ]
  where
    close expected actual =
      assertBool
        ("expected " <> show expected <> ", got " <> show actual)
        (and (zipWith (approxEqual exact) expected actual))

-- | The values of one parameter that starts at 1 and receives the given
-- gradients. Every parameter in the network gets the same treatment.
trajectory :: Optimizer -> [Double] -> [Double]
trajectory rule = map (S.head . flatten . fst) . drop 1 . scanl step (constant 1, start)
  where
    step state g = update rule (constant g) state
    constant :: Double -> Params '[1, 1]
    constant x = fromJust (unflatten (S.fromList [x, x]))

-- | Adam for one number, with sums written out instead of running averages.
referenceAdam :: [Double] -> [Double]
referenceAdam gradients = drop 1 (scanl (-) 1 (map change [1 .. length gradients]))
  where
    change t = 0.1 * average 0.9 id t / (sqrt (average 0.999 (^ (2 :: Int)) t) + 1e-8)
    average decay f t =
      sum [(1 - decay) * decay ^ (t - i) * f g | (i, g) <- zip [1 .. t] gradients]
        / (1 - decay ^ t)

serializeTests :: TestTree
serializeTests =
  testGroup
    "saving and loading"
    [ testProperty "decoding restores a model exactly" $
        forAll (Model <$> elements [minBound ..] <*> genParams @'[2, 3, 2]) $ \model ->
          decode (encode model) === Right model
    , testCase "another architecture is refused" $
        (decode saved :: Either DecodeError (Model '[2, 4, 2]))
          @?= Left (WrongSizes [2, 4, 2] [2, 3, 2])
    , testCase "missing numbers are refused" $
        decodeSame (unlines (init (lines saved)))
          @?= Left (Malformed "wrong number of parameters")
    , testCase "extra numbers are refused" $
        decodeSame (saved <> "1.0\n") @?= Left (Malformed "wrong number of parameters")
    , testCase "other text is refused" $
        decodeSame "hello" @?= Left (Malformed "missing header")
    ]
  where
    saved = encode (evalRand (initialize Tanh) (seeded 1) :: Model '[2, 3, 2])
    decodeSame = decode :: String -> Either DecodeError (Model '[2, 3, 2])

trainingTests :: TestTree
trainingTests =
  testGroup
    "training"
    [ testCase "learns exclusive or" $ do
        let model = evalRand (initialize Tanh) (seeded 1) :: Model '[2, 8, 2]
            final = train (Config (adam 0.05) 4) xor (seeded 2) model !! 199
        accuracyOn (trained final) xor @?= Right 1
    , testCase "learns the spiral and generalizes to new points" $ do
        let accuracy = accuracyOn (trained (spiralRun !! 99)) unseen
        assertBool ("accuracy was " <> show accuracy) (either (const False) (>= 0.9) accuracy)
    , testCase "the same seeds give the same model" $
        (spiralRun !! 2) @?= (spiralRun' !! 2)
    , testCase "no examples means no training" $
        length (train config V.empty (seeded 1) spiralModel) @?= 0
    ]
  where
    config = Config (adam 0.01) 32
    spiralModel = evalRand (initialize Tanh) (seeded 1) :: Model '[2, 32, 3]
    spiralRun = train config (evalRand (spiral 100) (seeded 2)) (seeded 3) spiralModel
    spiralRun' = train config (evalRand (spiral 100) (seeded 2)) (seeded 3) spiralModel
    unseen = evalRand (spiral 100) (seeded 4)

-- | Small sizes that are all different, so that mixing them up can't go
-- unnoticed.
type Small = SequenceModel 3 2 4 5 2

genFrom :: forall p. (Parameters p) => Gen p
genFrom = fromJust . unflatten . S.fromList <$> numbers (S.length (flatten (zero :: p)))

-- | Check the gradient of a function for every number in its input. The output
-- is reduced to one number by weighting its elements differently.
--
-- Inputs are kept small. Large weights make attention change so sharply that
-- finite differences are inaccurate.
checkAll
  :: forall p q. (Parameters p, Show p, Parameters q, Show q) => Diff p q -> Property
checkAll f =
  forAll (mapParams (* 0.3) <$> genFrom @p) $ \input -> forAll (genFrom @q) $ \weighting ->
    let weighted = Diff $ \q ->
          (S.sum (S.zipWith (*) (flatten q) (flatten weighting)), \d -> mapParams (* d) weighting)
        build = fromJust . unflatten @p . S.fromList
     in checkGradient
          closeEnough
          (evaluate (f >>> weighted) . build)
          (S.toList . flatten . gradient (f >>> weighted) . build)
          (S.toList (flatten input))

attentionTests :: TestTree
attentionTests =
  testGroup
    "attention"
    [ testProperty "matches a version written with lists" $
        forAll genFrom $ \weightsUsed -> forAll genFrom $ \x ->
          approxListProperty
            exact
            (concat (listAttention weightsUsed x))
            (S.toList (matElements (evaluate attend (weightsUsed, x :: Mat 3 4))))
    , testProperty "softmax gradient" $ checkAll (softmaxRows @3 @4)
    , testProperty "matrix product gradient, left" $
        forAll genFrom $
          \b -> checkAll (withInput b >>> matProduct @3 @4 @2)
    , testProperty "matrix product gradient, right" $
        forAll genFrom $
          \a -> checkAll (beside a >>> matProduct @3 @4 @2)
    , testProperty "layer gradient" $
        forAll genFrom $
          \x -> checkAll (withInput x >>> denseRows @3 @4 @2)
    , testProperty "attention gradient, parameters" $
        forAll genFrom $
          \x -> checkAll (withInput x >>> attend @3 @4)
    , testProperty "attention gradient, input" $
        forAll (mapParams (* 0.3) <$> genFrom) $
          \p -> checkAll (beside p >>> attend @3 @4)
    , testProperty "whole model gradient, parameters" $
        forAll genFrom $
          \x -> checkAll (withInput x >>> smallForward)
    , testProperty "whole model gradient, input" $
        forAll (mapParams (* 0.3) <$> genFrom) $
          \p -> checkAll (beside p >>> smallForward)
    , testProperty "attention weights add up to 1 in each row" $
        forAll genFrom $ \model -> forAll genFrom $ \x ->
          let shares = S.toList (matElements (attentionWeights (model :: Small) x))
           in approxListProperty exact [1, 1, 1] (map sum (chunks 3 shares))
                .&&. property (all (>= 0) shares)
    , testProperty "attention doesn't depend on the order of positions" $
        forAll genFrom $ \weightsUsed -> forAll genFrom $ \x ->
          let run rows =
                chunks 4 . S.toList . matElements . evaluate attend $
                  (weightsUsed :: Attention 4, fromJust (mat (S.fromList (concat rows))) :: Mat 3 4)
              rows0 = chunks 4 (S.toList (matElements (x :: Mat 3 4)))
           in approxListProperty exact (concat (reverse (run rows0))) (concat (run (reverse rows0)))
    , testProperty "recall examples have the right answer" $ \seed ->
        let (x, true) = V.head (evalRand (recall 1) (seeded seed))
            rows = map (splitAt 8) (chunks 12 (S.toList (matElements x)))
            asked = fst (last rows)
            oneAt i = [if i == j then 1 else 0 | j <- [0 .. 3]]
         in [v | (k, v) <- init rows, k == asked] === [oneAt (labelIndex true)]
    , testCase "learns to recall values from new examples" $ do
        let model0 = evalRand initializeSequence (seeded 1) :: SequenceModel 6 12 8 8 4
            loss (x, true) = withInput x >>> sequenceForward >>> softmaxCrossEntropy true
            runs =
              descend (Config (adam 0.01) 32) loss (evalRand (recall 1000) (seeded 2)) (seeded 3) model0
            model = snd (runs !! 14)
            unseen = V.toList (evalRand (recall 500) (seeded 4))
            correct = length [() | (x, true) <- unseen, predictSequence model x == true]
        assertBool ("correct: " <> show correct <> " of 500") (correct >= 450)
    ]
  where
    smallForward = sequenceForward :: Diff (Small, Mat 3 2) (Vec 2)
    beside a = Diff (\b -> ((a, b), snd))

-- | Attention straight from its definition, one position at a time.
listAttention :: Attention 4 -> Mat 3 4 -> [[Double]]
listAttention (Attention wq wk wv) x = map answer (times wq)
  where
    table m = chunks 4 (S.toList (matElements m))
    dot a b = sum (zipWith (*) a b)
    times w = [[dot row column | column <- transpose (table w)] | row <- table x]
    answer query =
      let raw = [exp (dot query key / 2) | key <- times wk]
          shares = map (/ sum raw) raw
       in [dot shares column | column <- transpose (times wv)]
