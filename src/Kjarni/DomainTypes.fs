namespace Kjarni

open System
open System.Collections.Generic

type Player =
    | Player1 = 0
    | Player2 = 1
    | Player3 = 2
    | Player4 = 3

type ICoreState =
    abstract PlayerTurn : Player
    abstract NumberOfPlayers : int
    abstract TurnNumber : int
    abstract Actions : unit -> CoreAction []
    /// Utilities of a terminal position, indexed by absolute seat. Called when Actions() is empty.
    /// Values are finite, in [0, 1], and sum to one (a symmetric draw splits the utility).
    abstract TerminalUtilities : unit -> float []
    /// Returns per-player scores (indexed by Player enum value, size == NumberOfPlayers)
    /// Used by the MCTS rollout to evaluate positions when max depth is reached.
    abstract Scores : unit -> float []

and CoreAction =
    | Deterministic of IDeterministicCoreAction
    | Stochastic of IStochasticCoreAction

and IDeterministicCoreAction =
    abstract State : unit -> ICoreState

and IStochasticCoreAction =
    abstract Outcomes : unit -> (int * ICoreState) []

type IEvaluator =
    abstract Evaluate : ICoreState -> int

/// A completed prior response from the inference server.
/// NodeId is an opaque identifier used to correlate the response back to the
/// parent MCTSState. Priors contains flattened child-state scores in the order
/// supplied to RequestPrior; deterministic actions contribute one entry and
/// stochastic actions contribute one per outcome. ValueEstimates optionally contains a
/// normalized per-player value distribution indexed by Player enum value.
/// DensePriors optionally carries a client-specific dense policy for export.
type PriorResponse =
  struct
    val NodeId: int64
    val Priors: float[]
    val ValueEstimates: float[]
    val DensePriors: float[]
    new(nodeId, priors, valueEstimates) =
        { NodeId = nodeId; Priors = priors; ValueEstimates = valueEstimates; DensePriors = Array.empty }
    new(nodeId, priors, valueEstimates, densePriors) =
        { NodeId = nodeId; Priors = priors; ValueEstimates = valueEstimates; DensePriors = densePriors }
  end

/// Asynchronous prior client for NN-guided MCTS search.
/// Fires non-blocking prior requests on node expansion and collects completed
/// responses after backpropagation.
type IPriorClient =
    /// Fast pre-check: returns true when the client can produce a meaningful
    /// prior for a node whose parent is in the given state.  Called before the
    /// expensive collectActionStates step so that the engine can skip nodes
    /// that the implementation would discard anyway (e.g. road-stage nodes
    /// in placement mode).
    abstract ShouldRequestPrior : parentState: ICoreState -> bool

    /// Enqueue an async prior request for the given node.
    /// nodeId — opaque identifier to correlate response back to the MCTSState.
    /// parentState — the state at the node being expanded (before any action).
    /// states — result states for each action (one per deterministic action,
    ///          one per stochastic outcome). The implementation is responsible
    ///          for serialization.
    /// actingPlayer — the player whose turn it is at the parent node.
    /// depth — depth from root (lower = higher priority).
    /// Returns the number of child-state inference entries sent to the model.
    /// Returns 0 when the implementation declines to send a request.
    abstract RequestPrior : nodeId: int64 * parentState: ICoreState * states: ICoreState[] * actingPlayer: int * depth: int -> int

    /// Collect completed prior responses matching the given set of node IDs.
    /// Only responses whose NodeId is in knownNodeIds are returned; others
    /// remain in the mailbox for subsequent calls (e.g. from other games
    /// sharing the same client).
    abstract CollectPriors : knownNodeIds: IReadOnlySet<int64> -> PriorResponse[]

    /// Drop pending responses belonging to a completed search, identified
    /// by the node IDs the caller still tracks. Entries whose NodeId is in
    /// knownNodeIds are removed; all other entries (which may belong to
    /// other concurrent searches sharing this client) are preserved.
    /// Implementations must NOT clear server-side queues, since those are
    /// shared with other concurrent callers.
    abstract Flush : knownNodeIds: IReadOnlySet<int64> -> unit

/// Completed asynchronous value evaluation for a batch of leaf states.
/// Values contains one per-player vector for each state supplied to Enqueue.
type LeafEvaluationResponse =
  struct
    val RequestId: int64
    val Values: float[][]
    val LatencyMs: int64
    new(requestId, values, latencyMs) =
        { RequestId = requestId; Values = values; LatencyMs = latencyMs }
  end

/// Shared, non-blocking neural leaf evaluator. Request IDs are opaque and
/// globally unique; implementations may batch requests from concurrent games.
type ILeafEvaluator =
    abstract Enqueue : requestId: int64 * states: ICoreState[] * priority: int -> bool
    abstract Collect : knownRequestIds: IReadOnlySet<int64> -> LeafEvaluationResponse[]
    /// Wait until a result may be available. Implementations must not busy-spin.
    abstract WaitForResults : timeoutMs: int -> bool
    /// Cancel local ownership of requests without disturbing other searches.
    abstract Cancel : requestIds: IReadOnlySet<int64> -> unit


type SimulationResult = 
  struct
    val mutable Rollouts: int
    val mutable ActionValues: float[]
    val mutable ElapsedTime: TimeSpan
  end

type IGameAI =
    // Calculates the best path for a given state.
    abstract RunSimulation : state: ICoreState -> SimulationResult

type IGameAIWithVariationPath =
    // Calculates the best path for a given state. A previously calculated best path can be provided from previous calculations to speed up
    // calculation time.
    abstract DetermineActionWithVariation : state: (ICoreState) -> variation: int [] -> int []

type searchTime =
    | Unlimited
    | Minutes of int
    | Seconds of int
    | MilliSeconds of int

type MCTSConfig =
    { SearchTime: searchTime
      MaxSimulations: int
      MaxRolloutDepth: int
      ExplorationConstant: float
      ActionRolloutLimit: int
      PriorClient: IPriorClient option
      LeafEvaluator: ILeafEvaluator option
      LeafBoundary: (ICoreState -> bool) option
      MaxTreeDepth: int
      /// Maximum pending neural evaluation groups per search.
      MaxPendingEvaluations: int
      LeafEvaluationTimeoutMs: int
      DrainTimeoutMs: int
      RootDirichletAlpha: float
      RootDirichletEpsilon: float
      ExplorationRandom: Random option }

    static member Default =
        { SearchTime = Unlimited
          MaxSimulations = System.Int32.MaxValue
          MaxRolloutDepth = 500
          ExplorationConstant = sqrt 2.
          ActionRolloutLimit = System.Int32.MaxValue
          PriorClient = None
          LeafEvaluator = None
          LeafBoundary = None
          MaxTreeDepth = System.Int32.MaxValue
          MaxPendingEvaluations = 32
          LeafEvaluationTimeoutMs = 500
          DrainTimeoutMs = 1000
          RootDirichletAlpha = 0.3
          RootDirichletEpsilon = 0.
          ExplorationRandom = None }
