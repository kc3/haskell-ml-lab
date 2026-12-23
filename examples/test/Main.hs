{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedStrings #-}

module Main (main) where

import Data.ByteString (ByteString)
import Data.ByteString.Char8 qualified as BC
import Data.Conduit.List qualified as CL
import Data.List.NonEmpty qualified as NonEmpty
import Data.Maybe (isNothing)
import Data.Vector qualified as V
import Data.Vector.Storable qualified as S
import ML.Core.RNG (evalRand, seeded)
import Occupancy
import StreamETL hiding (Config)
import StreamETL qualified as ETL
import Test.Tasty
import Test.Tasty.HUnit
import TypedNN

main :: IO ()
main = defaultMain (testGroup "examples" [parserTests, preparationTests, endToEndTest])

parse :: ByteString -> Either Rejection Reading
parse text = parseLine occupancyReading (Line 1 text False)

-- These lines follow the format of the real files, but the values are made up.
parserTests :: TestTree
parserTests =
  testGroup
    "parsing"
    [ testCase "reads a time in quotes" $
        parse "\"1\",\"2015-02-04 17:51:59\",20.5,30,400,700.25,0.004,1" @?= Right expected
    , testCase "reads a time without quotes" $
        parse "\"1\",2015-02-04 17:51:59,20.5,30,400,700.25,0.004,1" @?= Right expected
    , testCase "times are in seconds, across midnight" $
        fmap
          (subtract (time expected) . time)
          (parse "\"2\",2015-02-05 00:00:00,20.5,30,400,700.25,0.004,1")
          @?= Right (6 * 3600 + 8 * 60 + 1)
    , rejects "a date that doesn't exist" "\"1\",2015-02-30 17:51:59,1,2,3,4,5,1"
    , rejects "an hour that doesn't exist" "\"1\",2015-02-04 24:00:00,1,2,3,4,5,1"
    , rejects "an unknown class" "\"1\",2015-02-04 17:51:59,1,2,3,4,5,2"
    , rejects "a header" "\"date\",\"Temperature\",\"Humidity\""
    ]
  where
    -- 57057 days after 17 November 1858.
    expected =
      Reading
        "room"
        (57057 * 86400 + 17 * 3600 + 51 * 60 + 59)
        1
        (S.fromList [20.5, 30, 400, 700.25, 0.004])
    rejects name text =
      testCase ("rejects " <> name) $
        either (const (pure ())) (\r -> assertFailure ("accepted " <> show r)) (parse text)

preparationTests :: TestTree
preparationTests =
  testGroup
    "preparation"
    [ testCase "scaling centers features and leaves constant ones finite" $ do
        let vectors = [S.fromList [1, 7], S.fromList [2, 7], S.fromList [3, 7]]
            scaling = fitScaling (NonEmpty.fromList vectors)
        map (applyScaling scaling) vectors
          @?= [S.fromList [-1, 0], S.fromList [0, 0], S.fromList [1, 0]]
    , testCase "features of the right size are accepted" $
        fmap V.length (toExamples @2 [(S.fromList [1, 2], 0)]) @?= Just 1
    , testCase "features of the wrong size are refused" $
        isNothing (toExamples @3 [(S.fromList [1, 2], 0)]) @?= True
    , testCase "a class out of range is refused" $
        isNothing (toExamples @2 [(S.fromList [1, 2], 2)]) @?= True
    ]

-- | A made-up room where the light is on exactly when someone is there.
endToEndTest :: TestTree
endToEndTest = testCase "learns a simple rule from raw text" $ do
  loaded <-
    loadReadings defaultConfig{ETL.window = 5, headerLines = 1} (CL.sourceList [file])
  map rejectedLine (rejections loaded) @?= [2]
  let vectors = map featureVector (rows loaded)
      scaling = fitScaling (NonEmpty.fromList vectors)
      labelled = zip (map (applyScaling scaling) vectors) (map (target . reading) (rows loaded))
  case toExamples @FeatureCount labelled of
    Nothing -> assertFailure "features don't fit"
    Just examples -> do
      let model = evalRand (initialize Tanh) (seeded 1) :: Model '[FeatureCount, 2]
          final = train (Config (adam 0.05) 8) examples (seeded 2) model !! 49
      accuracyOn (trained final) examples @?= Right 1
  where
    file = BC.unlines ("header" : "not a reading" : map line [0 .. 119 :: Int])
    line i =
      let occupied = (i `div` 10) `mod` 2
       in BC.pack $
            "\"1\",2015-02-04 "
              <> two (i `div` 60)
              <> ":"
              <> two (i `mod` 60)
              <> ":00,20.5,30,"
              <> show (occupied * 400 + i `mod` 7)
              <> ",700,0.004,"
              <> show occupied
    two n = if n < 10 then '0' : show n else show n
