{-# LANGUAGE OverloadedStrings #-}

module Main (main) where

import Control.Exception (ErrorCall (..), throwIO, try)
import Control.Monad (void)
import Control.Monad.IO.Class (liftIO)
import Data.ByteString (ByteString)
import Data.ByteString qualified as B
import Data.ByteString.Char8 qualified as BC
import Data.Conduit
import Data.Conduit.List qualified as CL
import Data.Either (isLeft, lefts, rights)
import Data.List (isInfixOf)
import Data.Semigroup (Max (..))
import Data.Vector.Storable qualified as S
import ML.Testkit.Approx
import StreamETL
import System.Timeout (timeout)
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck hiding (reason)

main :: IO ()
main =
  defaultMain $
    testGroup "stream-etl" [lineTests, parseTests, windowTests, parallelTests, pipelineTests]

-- | Divide bytes into pieces of the given sizes, repeated as needed.
divide :: [Positive Int] -> ByteString -> [ByteString]
divide sizes = go (cycle (3 : map getPositive sizes))
  where
    go (n : ns) bytes
      | B.null bytes = []
      | otherwise = let (now, later) = B.splitAt n bytes in now : go ns later
    go [] _ = []

splitLines :: Int -> [ByteString] -> [Line]
splitLines limit pieces =
  runConduitPure (CL.sourceList pieces .| boundedLines limit .| CL.consume)

lineTests :: TestTree
lineTests =
  testGroup
    "lines"
    [ testProperty "match the standard function, however input is divided" $
        forAll (listOf (elements "ab\n")) $ \text sizes ->
          map content (splitLines 1000 (divide sizes (BC.pack text)))
            === map BC.pack (lines text)
    , testCase "are numbered from 1" $
        map lineNumber (splitLines 10 ["a\n\nb"]) @?= [1, 2, 3]
    , testCase "may end with a carriage return" $
        map content (splitLines 10 ["a\r", "\nb\r\n"]) @?= ["a", "b"]
    , testProperty "are cut at the limit without affecting later lines" $ \sizes ->
        splitLines 3 (divide sizes "abc\nabcdefgh\nxy")
          === [Line 1 "abc" False, Line 2 "abc" True, Line 3 "xy" False]
    ]

parseTests :: TestTree
parseTests =
  testGroup
    "parsing"
    [ testProperty "reads back a written reading" $
        forAll genReading $
          \r -> parseText (render r) === Right r
    , testCase "accepts signs and exponents" $
        fmap measurements (parseText "a,0,1,-1.5,2e3")
          @?= Right (S.fromList [-1.5, 2000])
    , rejects "a missing value" "a,0,1,2.5" "column 10"
    , rejects "an extra value" "a,0,1,2,3,4" "column 10"
    , rejects "text instead of a number" "a,0,1,x,3" "column 7"
    , rejects "NaN" "a,0,1,NaN,3" "column 7"
    , rejects "a number too large to represent" "a,0,1,2,1e999" "too large"
    , rejects "a time too large to represent" "a,99999999999999999999,1,2,3" "too large"
    , rejects "an empty sensor name" ",0,1,2,3" "column 1"
    , rejects "an empty line" "" "column 1"
    ]
  where
    rejects name text expected = testCase ("rejects " <> name) $
      case parseText text of
        Right r -> assertFailure ("accepted " <> show r)
        Left rejection -> do
          original rejection @?= text
          assertBool (reason rejection) (expected `isInfixOf` reason rejection)

parseText :: ByteString -> Either Rejection Reading
parseText text = parseLine (csvReading 2) (Line 1 text False)

genReading :: Gen Reading
genReading =
  Reading
    <$> elements ["a", "b", "c"]
    <*> choose (0, 100000)
    <*> choose (0, 1)
    <*> (S.fromList <$> vectorOf 2 (choose (-50, 50)))

render :: Reading -> ByteString
render r =
  BC.intercalate "," $
    [sensor r, BC.pack (show (time r)), BC.pack (show (target r))]
      <> map (BC.pack . show) (S.toList (measurements r))

windowTests :: TestTree
windowTests =
  testGroup
    "windows"
    [ testProperty "combine the latest values in order" $
        \(Positive size) (xs :: [[Int]]) ->
          summary (foldl (flip push) (emptyWindow size) xs)
            === if null xs then Nothing else Just (concat (lastN size xs))
    , testProperty "work for summaries that can't be undone" $
        \(Positive size) (NonEmpty (xs :: [Int])) ->
          fmap getMax (summary (foldl (flip push) (emptyWindow size) (map Max xs)))
            === Just (maximum (lastN size xs))
    , testProperty "mean and deviation match direct calculation" $
        forAll (listOf1 (choose (-100, 100))) $ \xs ->
          let combined = foldr1 (<>) (map (moments . S.singleton) xs)
           in approxListProperty
                Tolerance{relative = 1e-9, absolute = 1e-9}
                [directMean xs, directDeviation xs]
                [S.head (average combined), S.head (deviation combined)]
    ]

lastN :: Int -> [a] -> [a]
lastN n xs = drop (length xs - n) xs

directMean, directDeviation :: [Double] -> Double
directMean xs = sum xs / fromIntegral (length xs)
directDeviation [_] = 0
directDeviation xs =
  sqrt (sum [(x - directMean xs) ^ (2 :: Int) | x <- xs] / fromIntegral (length xs - 1))

-- | Fail instead of hanging if the threads deadlock.
withinSeconds :: IO a -> IO a
withinSeconds action =
  timeout 10000000 action >>= maybe (assertFailure "timed out") pure

parallelTests :: TestTree
parallelTests =
  testGroup
    "parallel mapping"
    [ testProperty "keeps the order when work takes uneven time" $
        \(xs :: [Int]) -> forAll (choose (1, 8)) $ \n -> ioProperty $ do
          let slow x = sum [1 .. (x * 7919) `mod` 5000] `seq` x + 1
          results <- withinSeconds (gather n slow (CL.sourceList xs))
          pure (results === map (+ 1) xs)
    , testCase "an exception in a worker reaches the caller"
        $ failsWith "worker"
        $ gather 4 (\x -> if x == 500 then error "worker" else x) numbers
    , testCase "an exception hidden inside a result reaches the caller" $
        failsWith "hidden" $
          mapOrdered 4 (\x -> [x, error "hidden"]) numbers $ \results ->
            runConduit (results .| CL.sinkNull)
    , testCase "an exception in the source reaches the caller"
        $ failsWith "source"
        $ gather 4 id (numbers >> liftIO (throwIO (ErrorCall "source")))
    , testCase "an exception in the consumer reaches the caller" $
        failsWith "consumer" $
          mapOrdered 4 id numbers $ \results ->
            runConduit (results .| CL.mapM_ (const (throwIO (ErrorCall "consumer"))))
    , testCase "stops when the consumer stops, even with endless input" $ do
        results <- withinSeconds $
          mapOrdered 4 (* 2) (CL.iterate (+ 1) (1 :: Int)) $
            \results -> runConduit (results .| CL.take 3)
        results @?= [2, 4, 6]
    ]
  where
    numbers = CL.sourceList [1 .. 1000 :: Int]
    gather n f source = mapOrdered n f source (\results -> runConduit (results .| CL.consume))
    failsWith message action = do
      result <- withinSeconds (try (void action))
      case result of
        Left (ErrorCall actual) -> actual @?= message
        Right () -> assertFailure "expected an exception"

runPipeline :: Config -> [ByteString] -> IO [Either Rejection Features]
runPipeline config pieces =
  withinSeconds . withPipeline config (csvReading 2) (CL.sourceList pieces) $
    \results -> runConduit (results .| CL.consume)

-- | Lines that may be valid or malformed.
genLines :: Gen [ByteString]
genLines = listOf (frequency [(4, render <$> genReading), (1, malformed)])
  where
    malformed =
      oneof
        [ elements ["", ",", "a,0,1,2", "a,0,1,x,3", "\255\0", BC.replicate 200 '7']
        , B.filter (/= 10) . BC.pack <$> listOf (elements "a,01x.-e\n")
        ]

config' :: Config
config' = defaultConfig{window = 3, chunkLines = 4, maxLineLength = 100}

pipelineTests :: TestTree
pipelineTests =
  testGroup
    "pipeline"
    [ testProperty "the number of workers doesn't change the output" $
        forAll genLines $ \input sizes ->
          forAll ((,) <$> choose (2, 8) <*> choose (1, 10)) $ \(n, size) ->
            ioProperty $ do
              one <- runPipeline config' [BC.unlines input]
              many <-
                runPipeline
                  config'{workers = n, chunkLines = size}
                  (divide sizes (BC.unlines input))
              pure (one === many)
    , testProperty "every line gives a result, and rejections keep their line numbers" $
        forAll genLines $ \input -> ioProperty $ do
          results <- runPipeline config'{workers = 3} [BC.unlines input]
          pure $
            length results === length input
              .&&. map rejectedLine (lefts results)
                === [n | (n, Left _) <- zip [1 ..] results]
    , testProperty "malformed lines don't affect the others" $
        forAll genLines $ \input -> ioProperty $ do
          let valid = [text | text <- input, B.length text <= 100, not (isLeft (parseText text))]
          mixed <- runPipeline config'{workers = 3} [BC.unlines input]
          clean <- runPipeline config' [BC.unlines valid]
          pure (rights mixed === rights clean)
    , testProperty "features match a direct calculation for each window" $
        forAll (listOf genReading) $ \readings -> ioProperty $ do
          results <- rights <$> runPipeline config' [BC.unlines (map render readings)]
          let direct i r =
                let past =
                      lastN 3 [m | (j, Reading s _ _ m) <- zip [0 ..] readings, j <= i, s == sensor r]
                 in [[m S.! c | m <- past] | c <- [0, 1]]
              check (i, r, f) =
                conjoin
                  [ matches (map directMean columns) (rollingMean f)
                  , matches (map directDeviation columns) (rollingDeviation f)
                  , matches (zipWith score columns (S.toList (measurements r))) (zScore f)
                  ]
                where
                  columns = direct i r
              score column x
                | directDeviation column > 0 = (x - directMean column) / directDeviation column
                | otherwise = 0
          pure (conjoin (map check (zip3 [0 :: Int ..] readings results)))
    , testCase "skips header lines but still counts them" $ do
        results <- runPipeline config'{headerLines = 1} ["sensor,time\nbad\n"]
        map rejectedLine (lefts results) @?= [2]
    ]
  where
    matches expected actual =
      approxListProperty Tolerance{relative = 1e-7, absolute = 1e-7} expected (S.toList actual)
