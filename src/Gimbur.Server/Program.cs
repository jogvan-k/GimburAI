using System.Diagnostics;
using System.Collections.Concurrent;
using System.Net;
using System.Text.Json.Serialization;
using Gimbur;
using Gimbur.Rules;
using Kjarni;
using static Kjarni.MCTS.Algorithm;

var builder = WebApplication.CreateBuilder(args);
const int maxSearchTimeMs = 5_000;
const int maxRolloutDepthLimit = 1_000;
const int maxSimulationLimit = 10_000;
var address = builder.Configuration["urls"] ?? "http://localhost:5123";
if (!Uri.TryCreate(address, UriKind.Absolute, out var listenUri) || listenUri.Scheme != "http"
    || !listenUri.IsLoopback || listenUri.AbsolutePath != "/" || !string.IsNullOrEmpty(listenUri.Query)
    || !string.IsNullOrEmpty(listenUri.Fragment) || !string.IsNullOrEmpty(listenUri.UserInfo))
    throw new InvalidOperationException("Gimbur.Server requires one loopback HTTP listen URL.");

builder.WebHost.ConfigureKestrel(options =>
{
    options.Limits.MaxRequestBodySize = 16 * 1024;
    if (listenUri.Host.Equals("localhost", StringComparison.OrdinalIgnoreCase))
        options.ListenLocalhost(listenUri.Port);
    else
        options.Listen(IPAddress.Parse(listenUri.IdnHost.Trim('[', ']')), listenUri.Port);
});

var models = new Dictionary<string, string>(StringComparer.Ordinal);
var verifiedModels = new ConcurrentDictionary<(string Url, BoardTopology Topology, int Seats), byte>();
foreach (var model in builder.Configuration.GetSection("InferenceModels").GetChildren())
{
    if (models.Count >= 16 || !Uri.TryCreate(model.Value, UriKind.Absolute, out var modelUri)
        || modelUri.Scheme is not ("http" or "https") || !string.IsNullOrEmpty(modelUri.UserInfo))
        throw new InvalidOperationException($"Invalid inference model configuration for '{model.Key}'.");
    models.Add(model.Key, modelUri.AbsoluteUri);
}
var maxSearches = Math.Clamp(Environment.ProcessorCount, 1, 4);
using var admission = new SemaphoreSlim(maxSearches);
long cancelledSearches = 0;

// Disable default ASP.NET request logging for cleaner output.
builder.Logging.ClearProviders();
builder.Logging.AddConsole();
builder.Logging.SetMinimumLevel(LogLevel.Warning);

var app = builder.Build();
app.Use(async (context, next) =>
{
    if (context.Connection.RemoteIpAddress is { } remote && IPAddress.IsLoopback(remote))
        await next(context);
    else
        context.Response.StatusCode = StatusCodes.Status403Forbidden;
});

app.MapGet("/health", () => Results.Ok(new { status = "ok" }));
app.MapGet("/diagnostics", () => Results.Ok(new
{
    activeSearches = maxSearches - admission.CurrentCount,
    cancelledSearches = Interlocked.Read(ref cancelledSearches),
    priorOutstanding = PriorClientPool.Outstanding,
    leafOutstanding = CatanStateLeafEvaluatorPool.Outstanding,
}));

app.MapPost("/choose-action", (ChooseActionRequest req, CancellationToken requestAborted) =>
{
    if (!string.Equals(req.RulesId, GameConfig.RulesId, StringComparison.Ordinal))
        return Results.BadRequest(new { error = "Incompatible rules", expected = GameConfig.RulesId });
    // 1. Validate AI mode.
    var aiMode = req.AiMode?.ToLowerInvariant() ?? "mcts-ai";
    if (aiMode is not ("mcts-ai" or "mcts-nn-ai"))
        return Results.BadRequest(new { error = $"Unknown aiMode: '{req.AiMode}'. Supported: mcts-ai, mcts-nn-ai" });

    string? inferenceUrl = null;
    if (aiMode == "mcts-nn-ai" && (req.ModelId is null || !models.TryGetValue(req.ModelId, out inferenceUrl)))
        return Results.BadRequest(new { error = "mcts-nn-ai requires a configured modelId" });
    if (aiMode == "mcts-ai" && req.ModelId is not null)
        return Results.BadRequest(new { error = "modelId requires mcts-nn-ai" });
    if (!SearchGuidanceNames.TryParse(req.GuidanceMode, out var guidance)
        || req.GuidanceMode is not null && inferenceUrl is null)
        return Results.BadRequest(new { error = "guidanceMode requires a supported neural guidance mode" });

    if (req.PriorMode is not null && !req.PriorMode.Equals("state", StringComparison.OrdinalIgnoreCase))
        return Results.BadRequest(new { error = $"Unknown priorMode: '{req.PriorMode}'. Supported: state" });

    // 2. Select config preset.
    var config = (req.Config?.ToLowerInvariant()) switch
    {
        "mini" or "m" => GameConfig.Mini,
        "small" or "sm" => GameConfig.Small,
        "standard" or "s" or null => GameConfig.Standard,
        _ => null,
    };
    if (config is null || req.PlayerCount < config.MinPlayers || req.PlayerCount > config.MaxPlayers)
        return Results.BadRequest(new { error = "Unsupported map or seat count" });

    var searchTimeMs = req.SearchTimeMs ?? 1000;
    var maxRolloutDepth = req.MaxRolloutDepth ?? 500;
    var maxSimulations = req.MaxSimulations ?? maxSimulationLimit;
    if (searchTimeMs is < 1 or > maxSearchTimeMs || maxRolloutDepth is < 0 or > maxRolloutDepthLimit
        || maxSimulations is < 1 or > maxSimulationLimit)
        return Results.BadRequest(new { error = "Invalid search budget" });
    if (requestAborted.IsCancellationRequested)
        return Results.StatusCode(StatusCodes.Status408RequestTimeout);

    // 3. Deserialize the game state.
    CatanState state;
    try
    {
        state = CatanState.DeserializeHumanReadable(config, req.PlayerCount, req.State);
        if (!state.HasConservedResourceSupply())
            return Results.BadRequest(new { error = "Player hands exceed the preset resource supply" });
    }
    catch (Exception ex)
    {
        return Results.BadRequest(new { error = "Failed to deserialize state", detail = ex.Message });
    }

    // 4. Get legal actions.
    var actions = state.Actions();
    if (actions.Length == 0)
        return Results.BadRequest(new { error = "No legal actions available (game may be over)" });

    // 5. If only one action, return it immediately (forced move).
    if (actions.Length == 1)
    {
        var forced = UnwrapCoreAction(actions[0]);
        return Results.Ok(new ChooseActionResponse
        {
            TypeTag = forced.TypeTag,
            Arg1 = forced.Arg1,
            Arg2 = forced.Arg2,
            ActionName = ActionName(forced.TypeTag),
            Visits = 0,
            WinRate = 0.0,
            TotalSimulations = 0,
            ElapsedMs = 0,
            AllActions =
            [
                new ActionInfo
                {
                    TypeTag = forced.TypeTag,
                    Arg1 = forced.Arg1,
                    Arg2 = forced.Arg2,
                    ActionName = ActionName(forced.TypeTag),
                    Visits = 0,
                    WinRate = 0.0,
                },
            ],
        });
    }

    // 6. Configure MCTS with optional NN prior client.
    using var deadline = CancellationTokenSource.CreateLinkedTokenSource(requestAborted);
    deadline.CancelAfter(searchTimeMs + 1_000);
    if (inferenceUrl is not null)
    {
        var key = (inferenceUrl, config.Map.Topology, req.PlayerCount);
        if (!verifiedModels.ContainsKey(key))
        {
            using var peer = new NnClient(inferenceUrl);
            try
            {
                peer.EnsureCompatibleModelAsync(config.Map.Topology, req.PlayerCount, deadline.Token)
                    .GetAwaiter().GetResult();
                verifiedModels.TryAdd(key, 0);
            }
            catch (InvalidDataException ex)
            {
                return Results.Conflict(new { error = ex.Message });
            }
            catch (Exception ex) when (ex is HttpRequestException or OperationCanceledException
                or System.Text.Json.JsonException)
            {
                return Results.StatusCode(StatusCodes.Status503ServiceUnavailable);
            }
        }
    }
    var priorClient = inferenceUrl is null || guidance == SearchGuidance.ValueOnly
        ? null : PriorClientPool.Get(inferenceUrl, includeValues: false);
    {
        var mctsConfig = new MCTSConfig(
            searchTime.NewMilliSeconds(searchTimeMs),
            maxSimulations: maxSimulations,
            maxRolloutDepth: maxRolloutDepth,
            explorationConstant: Math.Sqrt(2.0),
            actionRolloutLimit: int.MaxValue,
            priorClient: priorClient,
            leafEvaluator: inferenceUrl is null || guidance == SearchGuidance.PriorOnly
                ? null : CatanStateLeafEvaluatorPool.Get(inferenceUrl),
            leafBoundary: null,
            maxTreeDepth: int.MaxValue,
            maxPendingEvaluations: 32,
            leafEvaluationTimeoutMs: 500,
            drainTimeoutMs: 1000,
            rootDirichletAlpha: 0.3,
            rootDirichletEpsilon: 0.0,
            explorationRandom: null);

        var searchRandom = req.SearchSeed is int seed ? new Random(seed) : Random.Shared;
        var mcts = new Kjarni.MCTS.AI.MonteCarloTreeSearch(mctsConfig, searchRandom);
        var mctsRoot = new Kjarni.MCTS.Types.MCTSState((ICoreState)state);

        var sw = Stopwatch.StartNew();
        mcts.RunSimulation(mctsRoot, deadline.Token);
        sw.Stop();
        if (deadline.IsCancellationRequested)
        {
            Interlocked.Increment(ref cancelledSearches);
            var diagnostics = mcts.LatestLogInfo();
            app.Logger.LogWarning("Search cancelled after {Elapsed} ms with {LeafCancelled} leaf cancellations",
                sw.ElapsedMilliseconds, diagnostics.leafEvaluationsCancelled);
            return Results.StatusCode(StatusCodes.Status408RequestTimeout);
        }

        // 7. Extract best action.
        var bestPath = extractBestPath(mctsRoot);
        if (bestPath.IsEmpty)
            return Results.Problem("MCTS returned no result");

        var bestActionIndex = bestPath.Head;
        var bestAction = UnwrapCoreAction(actions[bestActionIndex]);
        var playerIndex = (int)state.PlayerTurn;

        // 8. Gather per-action statistics.
        var allActions = new List<ActionInfo>();
        for (var i = 0; i < actions.Length; i++)
        {
            var catanAction = UnwrapCoreAction(actions[i]);
            var stats = mctsRoot.ActionStats[i];
            var rollouts = stats.CompletedVisits;
            var winRate = rollouts > 0 && playerIndex < stats.ValueSums.Length
                ? stats.ValueSums[playerIndex] / rollouts
                : 0.0;
            allActions.Add(new ActionInfo
            {
                TypeTag = catanAction.TypeTag,
                Arg1 = catanAction.Arg1,
                Arg2 = catanAction.Arg2,
                ActionName = ActionName(catanAction.TypeTag),
                Visits = rollouts,
                WinRate = Math.Round(winRate, 4),
            });
        }

        // Sort by visits descending for readability.
        allActions.Sort((a, b) => b.Visits.CompareTo(a.Visits));

        var logInfo = mcts.LatestLogInfo();

        return Results.Ok(new ChooseActionResponse
        {
            TypeTag = bestAction.TypeTag,
            Arg1 = bestAction.Arg1,
            Arg2 = bestAction.Arg2,
            ActionName = ActionName(bestAction.TypeTag),
            Visits = allActions.First(a =>
                a.TypeTag == bestAction.TypeTag &&
                a.Arg1 == bestAction.Arg1 &&
                a.Arg2 == bestAction.Arg2).Visits,
            WinRate = allActions.First(a =>
                a.TypeTag == bestAction.TypeTag &&
                a.Arg1 == bestAction.Arg1 &&
                a.Arg2 == bestAction.Arg2).WinRate,
            TotalSimulations = logInfo.simulations,
            ElapsedMs = (int)sw.ElapsedMilliseconds,
            PriorNodesRequested = logInfo.priorNodesRequested,
            PriorActionsApplied = logInfo.priorActionsApplied,
            PriorActionsRequested = logInfo.priorActionsRequested,
            PriorInferencesRequested = logInfo.priorInferencesRequested,
            PriorActionsPerDepth = logInfo.priorActionsPerDepth is { Count: > 0 }
                ? new Dictionary<int, int>(logInfo.priorActionsPerDepth)
                : null,
            PriorModelInvocationsPerDepth = logInfo.priorInferencesPerDepth is { Count: > 0 }
                ? new Dictionary<int, int>(logInfo.priorInferencesPerDepth)
                : null,
            LeafEvaluationBatches = logInfo.leafEvaluationBatches,
            LeafEvaluationStates = logInfo.leafEvaluationStates,
            EvaluationFailures = logInfo.leafEvaluationFallbacks + logInfo.leafEvaluationTimeouts
                + logInfo.leafEvaluationsInvalid + logInfo.leafEvaluationsCancelled
                + (logInfo.priorNodesRequested > 0 && mctsRoot.Priors is null ? 1 : 0),
            AllActions = allActions,
        });
    }
}).AddEndpointFilter(async (context, next) =>
{
    if (!admission.Wait(0))
        return Results.StatusCode(StatusCodes.Status429TooManyRequests);
    try
    {
        return await next(context);
    }
    finally { admission.Release(); }
});

app.Run();

// --- Helper methods ---

static CatanAction UnwrapCoreAction(CoreAction coreAction)
{
    if (coreAction.IsDeterministic)
        return (CatanDeterministicAction)((CoreAction.Deterministic)coreAction).Item;
    if (coreAction.IsStochastic)
        return (CatanStochasticAction)((CoreAction.Stochastic)coreAction).Item;
    throw new InvalidOperationException($"Unknown CoreAction tag: {coreAction.Tag}");
}

static string ActionName(byte tag) => tag switch
{
    0 => "PlaceSettlement",
    1 => "PlaceRoad",
    2 => "RollDice",
    3 => "ChooseRobberTile",
    4 => "BuildCity",
    5 => "BankTrade",
    6 => "BuyDevCard",
    7 => "PlayKnight",
    8 => "PlayRoadBuilding",
    9 => "PlayMonopoly",
    10 => "PlayYearOfPlenty",
    11 => "EndTurn",
    12 => "ChooseRobberVictim",
    DiscardResourceAction.Tag => "DiscardResource",
    _ => $"Unknown({tag})",
};

// --- Request/Response types ---

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
record ChooseActionRequest
{
    public string? RulesId { get; init; }
    public string? GuidanceMode { get; init; }
    /// <summary>
    /// AI mode: "mcts-ai" (pure MCTS, default) or "mcts-nn-ai" (MCTS with NN prior guidance).
    /// </summary>
    public string? AiMode { get; init; }

    /// <summary>
    /// Game config preset: "mini", "small", or "standard" (default).
    /// </summary>
    public string? Config { get; init; }

    /// <summary>Number of players in the game.</summary>
    public int PlayerCount { get; init; }

    /// <summary>Human-readable serialized game state (11 pipe-delimited sections).</summary>
    public required string State { get; init; }

    /// <summary>MCTS search time limit in milliseconds (default: 1000).</summary>
    public int? SearchTimeMs { get; init; }

    /// <summary>Maximum rollout depth (default: 500).</summary>
    public int? MaxRolloutDepth { get; init; }
    public int? MaxSimulations { get; init; }

    /// <summary>Seed for speculative search; the caller samples the actual move outcome.</summary>
    public int? SearchSeed { get; init; }

    /// <summary>
    /// Configured inference model identifier, required for mcts-nn-ai.
    /// </summary>
    public string? ModelId { get; init; }

    /// <summary>Optional compatibility field. Only "state" is supported.</summary>
    public string? PriorMode { get; init; }

}

record ChooseActionResponse
{
    public byte TypeTag { get; init; }
    public int Arg1 { get; init; }
    public int Arg2 { get; init; }
    public required string ActionName { get; init; }
    public int Visits { get; init; }
    public double WinRate { get; init; }
    public int TotalSimulations { get; init; }
    public int ElapsedMs { get; init; }
    public int PriorNodesRequested { get; init; }
    public int PriorActionsApplied { get; init; }
    public int PriorActionsRequested { get; init; }
    public int PriorInferencesRequested { get; init; }
    public Dictionary<int, int>? PriorActionsPerDepth { get; init; }
    public Dictionary<int, int>? PriorModelInvocationsPerDepth { get; init; }
    public int LeafEvaluationBatches { get; init; }
    public int LeafEvaluationStates { get; init; }
    public int EvaluationFailures { get; init; }
    public required List<ActionInfo> AllActions { get; init; }
}

record ActionInfo
{
    public byte TypeTag { get; init; }
    public int Arg1 { get; init; }
    public int Arg2 { get; init; }
    public required string ActionName { get; init; }
    public int Visits { get; init; }
    public double WinRate { get; init; }
}
