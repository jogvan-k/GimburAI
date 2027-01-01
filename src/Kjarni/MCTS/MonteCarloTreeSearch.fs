module Kjarni.MCTS.AI

open System.Diagnostics
open System.Threading
open Kjarni
open Kjarni.Algorithms
open Kjarni.MCTS.Algorithm
open Kjarni.MCTS.Types

type MonteCarloTreeSearch(config: MCTSConfig, searchRandom: System.Random) =
    let mutable _logInfos: LogInfo list = List.empty
    let mutable _running = 0

    new(config) = MonteCarloTreeSearch(config, System.Random.Shared)

    member this.RunSimulation (root : MCTSState) =
        this.RunSimulation(root, CancellationToken.None)

    member this.RunSimulation (root: MCTSState, cancellation: CancellationToken) =
        this.RunSimulation(root, cancellation, false)

    /// Optionally complete a first visit on each unresolved root action before revisiting one.
    member this.RunSimulation (root: MCTSState, cancellation: CancellationToken, coverRootActions: bool) =
        if Interlocked.CompareExchange(&_running, 1, 0) <> 0 then
            invalidOp "This search instance is already running."
        try
            if not (root.TryBeginSearch()) then
                invalidOp "This search root is already in use."
            try this.RunOwnedSimulation(root, cancellation, coverRootActions)
            finally root.EndSearch()
        finally Volatile.Write(&_running, 0)

    member private _.RunOwnedSimulation (root: MCTSState, cancellation: CancellationToken, coverRootActions: bool) =
        let timer = Stopwatch.StartNew()

        let (result, priorStats, leafStats) =
            searchWithRandom searchRandom cancellation coverRootActions (
                root,
                config.MaxSimulations,
                timer,
                Utility.toStopwatchTics config.SearchTime,
                config.MaxRolloutDepth,
                config.ExplorationConstant,
                config.ActionRolloutLimit,
                config.PriorClient,
                config.LeafEvaluator,
                config.LeafBoundary,
                config.MaxTreeDepth,
                config.MaxPendingEvaluations,
                config.LeafEvaluationTimeoutMs,
                config.DrainTimeoutMs,
                config.RootDirichletAlpha,
                config.RootDirichletEpsilon,
                config.ExplorationRandom
            )

        // search() handles per-search Flush internally so that it can
        // hand the prior client the local set of node IDs it owned.

        let mutable logInfo = LogInfo()
        logInfo.simulations <- root.Rollouts
        logInfo.elapsedTime <- timer.Elapsed
        logInfo.reachedTerminal <- isResolved root
        logInfo.priorNodesRequested <- priorStats.priorNodesRequested
        logInfo.priorActionsRequested <- priorStats.priorActionsRequested
        logInfo.priorInferencesRequested <- priorStats.priorInferencesRequested
        logInfo.priorNodesApplied <- priorStats.priorNodesApplied
        logInfo.priorActionsApplied <- priorStats.priorActionsApplied
        logInfo.priorActionsPerDepth <- priorStats.priorActionsPerDepth
        logInfo.priorInferencesPerDepth <- priorStats.priorInferencesPerDepth
        logInfo.priorNodesSkipped <- priorStats.priorNodesSkipped
        logInfo.priorResponsesOrphaned <- priorStats.priorResponsesOrphaned
        logInfo.horizonSkips <- priorStats.horizonSkips
        logInfo.leafEvaluationsSubmitted <- leafStats.submitted
        logInfo.leafEvaluationsApplied <- leafStats.applied
        logInfo.leafEvaluationTimeouts <- leafStats.timeouts
        logInfo.leafEvaluationsInvalid <- leafStats.invalid
        logInfo.leafEvaluationsCancelled <- leafStats.cancelled
        logInfo.leafEvaluationFallbacks <- leafStats.fallback
        logInfo.leafEvaluationOrphans <- leafStats.orphan
        logInfo.leafEvaluationBatches <- leafStats.batches
        logInfo.leafEvaluationStates <- leafStats.states
        logInfo.leafEvaluationLatencyMs <- leafStats.latencyMs

        _logInfos <- logInfo :: _logInfos

        let mutable simulationResult = SimulationResult()
        simulationResult.Rollouts <- root.Rollouts
        simulationResult

    member _.LatestLogInfo() = List.head _logInfos
