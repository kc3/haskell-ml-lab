module Main (main) where

import IllTyped
import ML.Testkit.Approx
import ML.Testkit.Gradient
import ML.Testkit.Statistics
import ML.Testkit.Types
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck

main :: IO ()
main =
  defaultMain $
    testGroup "ml-testkit" [approxTests, gradientTests, statisticsTests, typeTests]

closeEnough :: Tolerance
closeEnough = Tolerance{relative = 1e-6, absolute = 1e-7}

approxTests :: TestTree
approxTests =
  testGroup
    "approximate equality"
    [ testCase "accepts a small relative difference" $
        approxEqual closeEnough 1e9 (1e9 + 1) @?= True
    , testCase "rejects a large relative difference" $
        approxEqual closeEnough 1 1.001 @?= False
    , testCase "rejects NaN" $
        approxEqual closeEnough (0 / 0) (0 / 0) @?= False
    , testCase "an infinity matches only itself" $ do
        approxEqual closeEnough infinity infinity @?= True
        approxEqual closeEnough infinity 1 @?= False
        approxEqual closeEnough infinity (-infinity) @?= False
    , testProperty "rejects lists of different lengths" $
        expectFailure (approxListProperty closeEnough [1, 2] [1])
    ]
  where
    infinity = 1 / 0

gradientTests :: TestTree
gradientTests =
  testGroup
    "gradient checking"
    [ testProperty "accepts a correct gradient" $ check gradF
    , testProperty "rejects a wrong gradient" $
        expectFailure (check (map (* 1.001) . gradF))
    ]
  where
    f = sum . map (\x -> x * sin x)
    gradF = map (\x -> sin x + x * cos x)
    check g = forAll (vectorOf 4 (choose (-5, 5))) (checkGradient closeEnough f g)

statisticsTests :: TestTree
statisticsTests =
  testGroup
    "statistics"
    [ testCase "mean and standard error" $
        estimateMean [1, 2, 3, 4, 5] @?= Just (Estimate 3 (sqrt 0.5))
    , testProperty "needs at least two samples" $
        \x -> (estimateMean [], estimateMean [x]) === (Nothing, Nothing)
    , testProperty "accepts a value inside the limit" $
        withinStdErrors 2 0 (Estimate 1.9 1)
    , testProperty "rejects a value outside the limit" $
        expectFailure (withinStdErrors 2 0 (Estimate 2.1 1))
    ]

typeTests :: TestTree
typeTests =
  testGroup
    "type errors"
    [ testCase "different sizes are rejected" $
        assertIllTyped "Couldn't match type" sizesDiffer
    , testCase "equal sizes are accepted" $ assertWellTyped sizesMatch
    , testCase "a nominal role blocks coercion" $
        assertIllTyped "Couldn't match type" nominalCoercion
    , testCase "a phantom role allows coercion" $ assertWellTyped phantomCoercion
    ]
