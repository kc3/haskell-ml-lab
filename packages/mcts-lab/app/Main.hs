{-# LANGUAGE LambdaCase #-}

-- | Play Connect 4 against the computer, or let programs play each other.
module Main (main) where

import Control.Concurrent.Async (forConcurrently)
import Control.Exception (evaluate)
import Control.Monad (forM, forM_, replicateM)
import Data.Word (Word64)
import GHC.Clock (getMonotonicTime)
import MCTSLab
import MCTSLab.Connect4
import ML.Core.RNG (Gen, evalRand, runRand, seeded, splitGen)
import Options.Applicative
import System.IO
import Text.Printf (printf)
import Text.Read (readMaybe)

data Command
  = Play Bool Double Word64
  | Watch Int Int Word64
  | Tournament Int Int Int Word64

commands :: Parser Command
commands =
  hsubparser $
    command
      "play"
      ( info
          ( Play
              <$> switch (long "second" <> help "Let the computer go first")
              <*> number "seconds" 1 "How long the computer thinks about each move"
              <*> seed
          )
          (progDesc "Play against the computer")
      )
      <> command
        "watch"
        ( info
            (Watch <$> games <*> depth <*> seed)
            (progDesc "Watch Monte Carlo tree search play alpha-beta")
        )
      <> command
        "tournament"
        ( info
            ( Tournament
                <$> number "pairs" 50 "Pairs of games for each match"
                <*> games
                <*> depth
                <*> seed
            )
            (progDesc "Compare all of the agents")
        )
  where
    games = number "games" 1000 "Random games before each move, for tree search"
    depth = number "depth" 6 "Moves to look ahead, for alpha-beta"
    seed = number "seed" 1 "Seed for all randomness"

number :: (Read a, Show a) => String -> a -> String -> Parser a
number name initial text =
  option auto (long name <> metavar "N" <> value initial <> showDefault <> help text)

main :: IO ()
main = do
  hSetBuffering stdout LineBuffering
  chosen <- execParser (info (commands <**> helper) (progDesc "Connect 4"))
  case chosen of
    Play computerFirst seconds seed ->
      interactive (if computerFirst then Second else First) seconds (seeded seed) emptyBoard
    Watch games depth seed ->
      watch (mctsAgent games) (alphaBetaAgent estimate depth) (seeded seed)
    Tournament pairs games depth seed ->
      tournament
        pairs
        [randomAgent, alphaBetaAgent estimate depth, mctsAgent games]
        (seeded seed)

-- | Play a game between a person and the computer.
interactive :: Player -> Double -> Gen -> Board -> IO ()
interactive human seconds gen board = do
  putStrLn ""
  putStr (showBoard board)
  case outcome board of
    Just Draw -> putStrLn "The game is a draw."
    Just (Win player) -> putStrLn (if player == human then "You win!" else "The computer wins.")
    Nothing
      | toMove board == human ->
          askMove board >>= mapM_ (\m -> interactive human seconds gen (play m board))
      | otherwise -> do
          let (searchGen, gen') = runRand splitGen gen
          deadline <- (+ max 0.01 seconds) <$> getMonotonicTime
          node <- thinkUntil deadline (drop 1 (search defaultExploration board searchGen))
          forM_ (mostVisited node) $ \move -> do
            printf "The computer plays %d after %d random games.\n" (move + 1) (visits node)
            interactive human seconds gen' (play move board)

-- | Take answers from a search until time runs out.
thinkUntil :: Double -> [Node Board] -> IO (Node Board)
thinkUntil deadline = go
  where
    go (node : rest) = do
      _ <- evaluate (visits node)
      now <- getMonotonicTime
      if now >= deadline then pure node else go rest
    go [] = error "thinkUntil: impossible, a search is endless"

-- | Ask until the answer is a legal move. 'Nothing' if the person leaves.
askMove :: Board -> IO (Maybe Int)
askMove board = do
  putStr "Your move (1-7, or q to quit): "
  hFlush stdout
  finished <- isEOF
  if finished
    then pure Nothing
    else
      getLine >>= \case
        "q" -> pure Nothing
        text -> case subtract 1 <$> readMaybe text of
          Just move | move `elem` legalMoves board -> pure (Just move)
          _ -> putStrLn "That isn't a legal move." >> askMove board

-- | Show every position of a game between two agents.
watch :: Agent Board -> Agent Board -> Gen -> IO ()
watch first second = go emptyBoard
  where
    go board gen = do
      putStrLn ""
      putStr (showBoard board)
      case outcome board of
        Just Draw -> putStrLn "The game is a draw."
        Just (Win player) -> putStrLn (agentName (agentFor player) <> " wins.")
        Nothing -> do
          let agent = agentFor (toMove board)
              (move, gen') = runRand (chooseMove agent board) gen
          forM_ move $ \m -> do
            printf "%s plays %d.\n" (agentName agent) (m + 1)
            go (play m board) gen'
    agentFor player = if player == First then first else second

-- | Play a match between every two agents.
tournament :: Int -> [Agent Board] -> Gen -> IO ()
tournament pairs agents gen = do
  printf "%d games per match, starting from random 2-move openings\n\n" (2 * pairs)
  printf
    "%-22s %-22s %5s %6s %7s %9s  %s\n"
    "agent"
    "opponent"
    "wins"
    "draws"
    "losses"
    "win rate"
    "95% interval"
  results <- forM (zip matches matchGens) $ \((a, b), matchGen) -> do
    -- Each pair of games has its own generator, so the results don't depend on
    -- how the work is divided between threads.
    let gens = evalRand (replicateM pairs splitGen) matchGen
    tally <-
      mconcat <$> forConcurrently gens (evaluate . evalRand (playPair 2 emptyBoard a b))
    let (low, high) = winRateInterval tally
    printf
      "%-22s %-22s %5d %6d %7d %8.1f%%  %.1f%% to %.1f%%\n"
      (agentName a)
      (agentName b)
      (wins tally)
      (draws tally)
      (losses tally)
      (100 * winRate tally)
      (100 * low)
      (100 * high)
    pure tally
  printf "\n%d games in total\n" (2 * pairs * length results)
  where
    matches = [(a, b) | (i, a) <- numbered, (j, b) <- numbered, i > j]
    numbered = zip [0 :: Int ..] agents
    matchGens = evalRand (replicateM (length matches) splitGen) gen
