{-# LANGUAGE TypeFamilies #-}

module Main (main) where

import Control.Monad (forM_, replicateM)
import Data.Maybe (fromJust, isJust, isNothing)
import MCTSLab
import MCTSLab.Connect4 qualified as C4
import MCTSLab.TicTacToe qualified as T3
import ML.Core.RNG (Rand, evalRand, seeded, uniformInt)
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck

main :: IO ()
main =
  defaultMain $
    testGroup "mcts-lab" [ruleTests, alphaBetaTests, mctsTests, agentTests]

-- | The number of positions exactly this many moves ahead, counting each order
-- of moves separately.
positions :: Int -> Tree s -> Int
positions 0 _ = 1
positions n tree = sum (map (positions (n - 1) . snd) (branches tree))

-- | The number of complete games.
completeGames :: Tree s -> Int
completeGames tree = case branches tree of
  [] -> 1
  next -> sum (map (completeGames . snd) next)

-- | Moves of a random game, which may stop early.
genMoves :: Gen [Int]
genMoves = do
  size <- choose (0, 42)
  go size C4.emptyBoard
  where
    go :: Int -> C4.Board -> Gen [Int]
    go n board
      | n <= 0 || null (legalMoves board) = pure []
      | otherwise = do
          move <- elements (legalMoves board)
          (move :) <$> go (n - 1) (play move board)

board4 :: [Int] -> C4.Board
board4 = fromJust . C4.fromMoves

-- | A slow but obvious way to find four in a row.
winnerOnGrid :: C4.Board -> Maybe Player
winnerOnGrid board =
  case [ player
       | player <- [First, Second]
       , column <- [0 .. 6]
       , row <- [0 .. 5]
       , (dx, dy) <- [(1, 0), (0, 1), (1, 1), (1, -1)]
       , all
           (\i -> at (column + i * dx) (row + i * dy) == Just player)
           [0 .. 3]
       ] of
    player : _ -> Just player
    [] -> Nothing
  where
    at column row
      | column < 0 || column > 6 || row < 0 || row > 5 = Nothing
      | otherwise = C4.pieceAt board column row

ruleTests :: TestTree
ruleTests =
  testGroup
    "rules"
    [ testCase "tic-tac-toe has 255168 games" $
        completeGames (gameTree T3.emptyBoard) @?= 255168
    , testCase "Connect 4 has the published numbers of positions" $
        [positions n (gameTree C4.emptyBoard) | n <- [1 .. 7]]
          @?= [7, 49, 343, 2401, 16807, 117649, 823536]
    , testProperty "Connect 4 wins match a search of the grid" $
        forAll genMoves $ \moves ->
          let board = board4 moves
              expected = case winnerOnGrid board of
                Just player -> Just (Win player)
                Nothing
                  | length moves == 42 -> Just Draw
                  | otherwise -> Nothing
           in outcome board === expected
    , testProperty "Connect 4 pieces land on top of each other" $
        forAll genMoves $ \moves ->
          let board = board4 moves
              stack c = [p | (p, m) <- zip (cycle [First, Second]) moves, m == c]
           in conjoin
                [ [C4.pieceAt board c r | r <- [0 .. 5]]
                    === take 6 (map Just (stack c) <> repeat Nothing)
                | c <- [0 .. 6]
                ]
    , testCase "a full column is not a legal move" $
        isNothing (C4.fromMoves (replicate 7 3)) @?= True
    ]

alphaBetaTests :: TestTree
alphaBetaTests =
  testGroup
    "alpha-beta"
    [ testProperty "gives the same score as minimax with no more work" $
        forAll genMoves $ \moves -> forAll (choose (0, 4)) $ \depth ->
          let tree = gameTree (board4 moves)
              full = minimax C4.estimate depth tree
              pruned = alphaBeta C4.estimate depth tree
           in score pruned === score full .&&. property (visited pruned <= visited full)
    , testProperty "chooses a move that is as good as any" $
        forAll genMoves $ \moves ->
          let board = board4 moves
              value m = negate (score (minimax C4.estimate 2 (gameTree (play m board))))
           in case bestMove C4.estimate 3 board of
                Nothing -> property (isJust (outcome board))
                Just (move, s) ->
                  (s, value move) === (maximum (map value (legalMoves board)), s)
    , testCase "never builds branches that can't matter" $
        -- After the first choice guarantees 3, the reply worth 2 rules out the
        -- second choice. Looking at the reply after it would be an error.
        score (alphaBeta toyValue 2 (gameTree toy)) @?= 3
    , testCase "tic-tac-toe is a draw" $
        score (alphaBeta (const 0) 9 (gameTree T3.emptyBoard)) @?= 0
    , testProperty "wins at once when it can" $
        forAll genMoves $ \moves ->
          let board = board4 moves
              winning = [m | m <- legalMoves board, isJust (outcome (play m board)), won (play m board)]
              won b = outcome b == Just (Win (toMove board))
           in not (null winning) ==>
                fmap ((`elem` winning) . fst) (bestMove C4.estimate 4 board) === Just True
    ]
  where
    toy = Choice First [reply [Leaf 3, Leaf 5], reply [Leaf 2, error "this should not be built"]]
    reply = Choice Second
    toyValue s = case s of
      Leaf n -> n
      Choice _ _ -> 0

-- | A game written out as a tree. Values are for the first player, who is also
-- the one to move at the leaves.
data Toy = Choice Player [Toy] | Leaf Int

instance Game Toy where
  type Move Toy = Int
  toMove (Choice player _) = player
  toMove (Leaf _) = First
  legalMoves (Choice _ options) = [0 .. length options - 1]
  legalMoves (Leaf _) = []
  play i (Choice _ options) = options !! i
  play _ leaf = leaf
  outcome _ = Nothing

mctsMove :: (Game s) => Int -> s -> Int -> Maybe (Move s)
mctsMove games s seed = evalRand (chooseMove (mctsAgent games) s) (seeded (fromIntegral seed))

mctsTests :: TestTree
mctsTests =
  testGroup
    "Monte Carlo tree search"
    [ testCase "finds immediate wins and blocks immediate losses" $
        forM_ tactics $ \(name, moves, answer) ->
          forM_ [1 .. 5] $ \seed ->
            assertEqual name (Just answer) (mctsMove 1000 (board4 moves) seed)
    , testCase "never loses tic-tac-toe to a perfect player" $
        -- 2000 games per move isn't enough: it loses about 1 game in 200.
        forM_ [1 .. 20] $ \seed -> do
          let play' a b = evalRand (playGame a b T3.emptyBoard) (seeded seed)
          assertBool "lost going first" (play' (mctsAgent 10000) perfect /= Win Second)
          assertBool "lost going second" (play' perfect (mctsAgent 10000) /= Win First)
    , testProperty "the same seed gives the same move" $
        forAll genMoves $ \moves seed ->
          mctsMove 50 (board4 moves) seed === mctsMove 50 (board4 moves) seed
    , testProperty "every game is counted once" $
        forAll genMoves $ \moves -> forAll (choose (0, 200)) $ \n ->
          let node = search defaultExploration (board4 moves) (seeded 1) !! n
              tried = sum (map timesTried (statistics node))
           in (visits node, tried) === (n, if null (legalMoves (board4 moves)) then 0 else n)
    , testCase "a finished game has no move" $
        mctsMove 100 (board4 [0, 1, 0, 1, 0, 1, 0]) 1 @?= Nothing
    ]
  where
    tactics =
      [ ("wins upwards", [3, 0, 3, 1, 3, 0], 3)
      , ("blocks upwards", [0, 3, 1, 3, 6, 3], 3)
      , ("wins sideways", [0, 0, 1, 1, 2, 2], 3)
      , ("blocks sideways", [1, 0, 2, 6, 3], 4)
      ]

-- | Chooses at random among the best moves in tic-tac-toe.
perfect :: Agent T3.Board
perfect = Agent "perfect" $ \board ->
  let value m = negate (score (alphaBeta (const 0) 9 (gameTree (play m board))))
      scored = [(value m, m) | m <- legalMoves board]
      best = [m | (v, m) <- scored, v == maximum (map fst scored)]
   in if null best then pure Nothing else Just . (best !!) <$> uniformInt (length best)

agentTests :: TestTree
agentTests =
  testGroup
    "agents"
    [ testCase "stronger agents beat a random one" $ do
        beatsRandom (alphaBetaAgent C4.estimate 4)
        beatsRandom (mctsAgent 200)
    , testCase "an agent playing itself scores exactly half" $
        -- Both games of a pair are the same game with the sides swapped.
        winRate (versus 10 (alphaBetaAgent C4.estimate 2) (alphaBetaAgent C4.estimate 2)) @?= 0.5
    , testCase "win rate counts draws as half" $ winRate (Tally 1 2 1) @?= 0.5
    , testCase "the interval for a perfect record leaves room for doubt" $ do
        let (low, high) = winRateInterval (Tally 10 0 0)
        assertBool (show (low, high)) (low > 0.7 && low < 0.75 && high > 0.999)
    ]
  where
    beatsRandom agent = do
      let tally = versus 10 agent randomAgent
      assertBool (agentName agent <> ": " <> show tally) (winRate tally >= 0.9)
    versus :: Int -> Agent C4.Board -> Agent C4.Board -> Tally
    versus pairs a b = evalRand (mconcat <$> pairsOf pairs a b) (seeded 3)
    pairsOf :: Int -> Agent C4.Board -> Agent C4.Board -> Rand [Tally]
    pairsOf n a b = replicateM n (playPair 2 C4.emptyBoard a b)
