using System.CommandLine;
using System.Text.Json;
using System.CommandLine.Parsing;
using Gimbur.Cli;

namespace Gimbur.Commands;

internal static class RootCommandFactory
{
    private const string RootDescription = "Gimbur – Settlers of Catan simulator";

    internal static RootCommand Create()
    {
        var rootCommand = new RootCommand(RootDescription);

        var configOption = new Option<FileInfo?>("--config", "-c")
        {
            Description = "Path to a configuration file",
            Recursive = true,
        };
        var seedOption = new Option<int?>("--seed")
        {
            Description = "Random seed to ensure reproducibility",
            Recursive = true,
        };
        var mapConfigOption = new Option<string?>("--map-config")
        {
            Description = "Map layout identifier (mini, small, or standard)",
            Recursive = true,
        };
        var verbosityOption = new Option<string>("--verbosity", "-v")
        {
            Description = "Logging verbosity for simulation output",
            Recursive = true,
        };

        // Add -q and --verbose as a separate options for verbosity.
        Option<bool> quietOption = new("-q")
        {
            Description = "Set verbosity to quiet (shorthand for --verbosity quiet)",
            Recursive = true
        };
        Option<bool> verboseOption = new("--verbose")
        {
            Description = "Set verbosity to verbose (shorthand for --verbosity verbose)",
            Recursive = true
        };
        // Handle both short and long forms.
        verbosityOption.Validators.Add(result =>
        {
            if (result.Tokens.Count == 0)
            {
                return; // Allow default value.
            }

            string value = result.Tokens.Single().Value.ToLowerInvariant();
            string[] validValues = new[] { "quiet", "q", "minimal", "m", "normal", "n", "detailed", "d", "diagnostic", "diag" };

            if (!validValues.Contains(value))
            {
                result.AddError($"Argument '{value}' not recognized. Must be one of: 'q[uiet]', 'm[inimal]', 'n[ormal]', 'd[etailed]', 'diag[nostic]'");
            }
        });

        var globals = new
        {
            Config = configOption,
            Seed = seedOption,
            MapConfiguration = mapConfigOption,
            Verbosity = verbosityOption,
            Quiet = quietOption,
            Verbose = verboseOption,
        };

        rootCommand.Options.Add(globals.Config);
        rootCommand.Options.Add(globals.Seed);
        rootCommand.Options.Add(globals.MapConfiguration);
        rootCommand.Options.Add(globals.Verbosity);

        rootCommand.Subcommands.Add(CreateSimulateCommand(globals));
        rootCommand.Subcommands.Add(CreateBenchmarkCommand(globals));
        rootCommand.Subcommands.Add(CreateReplayCommand());

        rootCommand.SetAction(parserResults => Console.WriteLine("Gimbur CLI – use --help to explore commands."));

        return rootCommand;
    }

    private static Command CreateReplayCommand()
    {
        var data = new Option<DirectoryInfo>("--data") { Required = true };
        var count = new Option<int>("--games") { DefaultValueFactory = _ => 20 };
        var command = new Command("replay", "Validate recorded full-state games against seeded chance and legal moves.")
        {
            data, count,
        };
        command.SetAction(result =>
        {
            try
            {
                var (games, moves) = RecordedGameReplay.Verify(result.GetValue(data)!, result.GetValue(count));
                Console.WriteLine($"Verified {games} recorded games and {moves} legal transitions.");
                return 0;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException
                or KeyNotFoundException or InvalidOperationException or ArgumentOutOfRangeException)
            {
                Console.Error.WriteLine(ex.Message);
                return 2;
            }
        });
        return command;
    }

    private static Command CreateSimulateCommand(dynamic globals)
    {
        var noOfGamesOption = new Option<uint>("--games", "-g")
        {
            Description = "Number of games to simulate",
            DefaultValueFactory = _ => 1
        };
        var noOfPlayersOption = new Option<int>("--players", "-p")
        {
            Description = "Player count for the simulation",
        };
        noOfPlayersOption.Validators.Add(result =>
        {
            if (result.Tokens.Count == 0)
            {
                return; // Allow empty value
            }

            var value = result.GetValue(noOfPlayersOption);
            if (!(1 <= value && value <= 4))
            {
                result.AddError($"Argument '{value}' must be between 1 and 4");
            }
        });

        var exportOption = new Option<FileInfo?>("--export")
        {
            Description = "Path for training data export (file for jsonl, directory for json)",
        };

        var exportFormatOption = new Option<ExportFormat>("--export-format")
        {
            Description = "Export format: none, jsonl (single file), or json (one file per game)",
            DefaultValueFactory = _ => ExportFormat.Jsonl,
        };

        var exportTypeOption = new Option<ExportType>("--export-type")
        {
            Description = "Export schema: GameState, InitialPlacement, or PlacementAndState",
            DefaultValueFactory = _ => ExportType.GameState,
        };

        var searchTimeOption = new Option<int>("--search-time")
        {
            Description = "MCTS search time limit in milliseconds per decision",
            DefaultValueFactory = _ => 1000
        };
        var placementSearchTimeOption = new Option<int>("--placement-search-time")
        {
            Description = "Combined export placement MCTS budget in milliseconds",
            DefaultValueFactory = _ => 16000,
        };
        var mainGameSearchTimeOption = new Option<int>("--main-game-search-time")
        {
            Description = "Combined export main-game MCTS budget in milliseconds",
            DefaultValueFactory = _ => 8000,
        };

        var maxSimulationsOption = new Option<int>("--max-simulations")
        {
            Description = "Maximum MCTS simulations per decision (default: unlimited, time-limited)",
            DefaultValueFactory = _ => int.MaxValue
        };

        var maxRolloutDepthOption = new Option<int>("--max-rollout-depth")
        {
            Description = "Maximum rollout depth for MCTS simulations (default: 500)",
            DefaultValueFactory = _ => 500
        };

        var actionRolloutLimitOption = new Option<int>("--action-rollout-limit")
        {
            Description = "Stop MCTS search when any action reaches this many rollouts (default: unlimited)",
            DefaultValueFactory = _ => int.MaxValue
        };

        var noSymmetriesOption = new Option<bool>("--no-symmetries")
        {
            Description = "Disable board symmetry permutations in exported training data",
        };

        var priorOption = new Option<bool>("--prior")
        {
            Description = "Enable async NN prior evaluation during MCTS search (requires running inference server)",
        };

        var nnUrlOption = new Option<string>("--nn-url")
        {
            Description = "Base URL of the NN inference server (e.g. http://localhost:8000)",
            DefaultValueFactory = _ => "http://localhost:8000",
        };
        var placementOnlyOption = new Option<bool>("--placement-only")
        {
            Description = "Stop MCTS expansion at the placement/main-game boundary (RollDiceAction). " +
                          "The game loop ends when the best action is a HorizonAction.",
        };
        var greedySeatOption = new Option<int>("--greedy-seat")
        {
            Description = "Use the benchmark greedy player in seat 1 or 2 for full-game Mini neural simulation (0: self-play).",
        };

        var parallelismOption = new Option<int>("--parallelism")
        {
            Description = "Maximum games simulated concurrently (default: 4 with NN priors, otherwise all processors)",
            DefaultValueFactory = _ => 0,
        };
        var maxPendingEvaluationsOption = new Option<int>("--max-pending-evaluations")
        {
            Description = "Maximum asynchronous neural leaf requests per search",
            DefaultValueFactory = _ => 32,
        };
        var leafEvaluationTimeoutOption = new Option<int>("--leaf-evaluation-timeout")
        {
            Description = "Neural leaf request timeout in milliseconds",
            DefaultValueFactory = _ => 500,
        };
        var drainTimeoutOption = new Option<int>("--drain-timeout")
        {
            Description = "Maximum post-search neural response drain time in milliseconds",
            DefaultValueFactory = _ => 1000,
        };

        var command = new Command("simulate", "Run Settlers of Catan AI self-play simulations.")
        {
          noOfGamesOption,
          noOfPlayersOption,
          exportOption,
          exportFormatOption,
          exportTypeOption,
          searchTimeOption,
          placementSearchTimeOption,
          mainGameSearchTimeOption,
          maxSimulationsOption,
          maxRolloutDepthOption,
          actionRolloutLimitOption,
          noSymmetriesOption,
          priorOption,
          nnUrlOption,
          placementOnlyOption,
          greedySeatOption,
          parallelismOption,
          maxPendingEvaluationsOption,
          leafEvaluationTimeoutOption,
          drainTimeoutOption,
        };

        command.SetAction(parseResult =>
        {
            // ── Load config file if provided ─────────────────────────
            JsonElement cfg = default;
            FileInfo? configFile = parseResult.GetValue(globals.Config);
            if (configFile is not null)
                cfg = ConfigLoader.Load(configFile);

            uint noOfGames = parseResult.GetValue(noOfGamesOption);
            int seed = parseResult.GetValue(globals.Seed) ?? new Random().Next();
            int noOfPlayers = parseResult.GetValue(noOfPlayersOption);
            string? mapConfig = parseResult.GetValue(globals.MapConfiguration);
            string? verbosity = ParseVerbosity(parseResult, globals);
            FileInfo? export = parseResult.GetValue(exportOption);
            ExportFormat exportFormat = parseResult.GetValue(exportFormatOption);
            ExportType exportType = parseResult.GetValue(exportTypeOption);
            int searchTimeMs = parseResult.GetValue(searchTimeOption);
            int placementSearchTimeMs = parseResult.GetValue(placementSearchTimeOption);
            int mainGameSearchTimeMs = parseResult.GetValue(mainGameSearchTimeOption);
            int maxSimulations = parseResult.GetValue(maxSimulationsOption);
            int maxRolloutDepth = parseResult.GetValue(maxRolloutDepthOption);
            int actionRolloutLimit = parseResult.GetValue(actionRolloutLimitOption);
            bool noSymmetries = parseResult.GetValue(noSymmetriesOption);
            bool prior = parseResult.GetValue(priorOption);
            string nnUrl = parseResult.GetValue(nnUrlOption)!;
            bool placementOnly = parseResult.GetValue(placementOnlyOption);
            int greedySeat = parseResult.GetValue(greedySeatOption);
            int parallelism = parseResult.GetValue(parallelismOption);
            int maxPendingEvaluations = parseResult.GetValue(maxPendingEvaluationsOption);
            int leafEvaluationTimeoutMs = parseResult.GetValue(leafEvaluationTimeoutOption);
            int drainTimeoutMs = parseResult.GetValue(drainTimeoutOption);
            var maxErrorsPerGame = 5;
            var maxErrorRatePerGame = 0.02;
            var minimumRequestsForRate = 50;
            var discardGamesWithFallbacks = false;
            var maxDiscardedGames = 20;
            var maxDiscardRate = 0.05;
            var minimumAttemptsForDiscardRate = 50;
            var maxConsecutiveDiscards = 5;
            var greedyPrior = false;
            var greedyPriorUniformMix = 0.25;
            var rootDirichletAlpha = 0.3;
            var rootDirichletEpsilon = 0.0;
            var visitTemperature = 0.0;
            var temperatureMoves = 0;

            // ── Apply config file defaults for simulate ──────────────
            if (cfg.ValueKind == JsonValueKind.Object)
            {
                if (!WasProvided(parseResult, "--games", "-g"))
                    noOfGames = ConfigLoader.GetUInt(cfg, "games") ?? noOfGames;
                if (!WasProvided(parseResult, "--seed"))
                    seed = ConfigLoader.GetInt(cfg, "seed") ?? seed;
                if (!WasProvided(parseResult, "--players", "-p"))
                    noOfPlayers = ConfigLoader.GetInt(cfg, "players") ?? noOfPlayers;
                if (!WasProvided(parseResult, "--map-config"))
                    mapConfig = ConfigLoader.GetString(cfg, "mapConfig") ?? mapConfig;
                if (!WasProvided(parseResult, "--export"))
                {
                    var exportPath = ConfigLoader.GetString(cfg, "export");
                    if (exportPath is not null)
                        export = new FileInfo(exportPath);
                }
                if (!WasProvided(parseResult, "--export-format"))
                {
                    var fmt = ConfigLoader.GetString(cfg, "exportFormat");
                    if (fmt is not null && Enum.TryParse<ExportFormat>(fmt, ignoreCase: true, out var ef))
                        exportFormat = ef;
                }
                if (!WasProvided(parseResult, "--export-type"))
                {
                    var et = ConfigLoader.GetString(cfg, "exportType");
                    if (et is not null && Enum.TryParse<ExportType>(et, ignoreCase: true, out var etv))
                        exportType = etv;
                }
                if (!WasProvided(parseResult, "--search-time"))
                    searchTimeMs = ConfigLoader.GetInt(cfg, "searchTimeMs") ?? searchTimeMs;
                if (!WasProvided(parseResult, "--placement-search-time"))
                    placementSearchTimeMs = ConfigLoader.GetInt(cfg, "placementSearchTimeMs") ?? placementSearchTimeMs;
                if (!WasProvided(parseResult, "--main-game-search-time"))
                    mainGameSearchTimeMs = ConfigLoader.GetInt(cfg, "mainGameSearchTimeMs") ?? mainGameSearchTimeMs;
                if (!WasProvided(parseResult, "--max-simulations"))
                    maxSimulations = ConfigLoader.GetInt(cfg, "maxSimulations") ?? maxSimulations;
                if (!WasProvided(parseResult, "--max-rollout-depth"))
                    maxRolloutDepth = ConfigLoader.GetInt(cfg, "maxRolloutDepth") ?? maxRolloutDepth;
                if (!WasProvided(parseResult, "--action-rollout-limit"))
                    actionRolloutLimit = ConfigLoader.GetInt(cfg, "actionRolloutLimit") ?? actionRolloutLimit;
                if (!WasProvided(parseResult, "--no-symmetries"))
                    noSymmetries = ConfigLoader.GetBool(cfg, "noSymmetries") ?? noSymmetries;
                if (!WasProvided(parseResult, "--prior"))
                    prior = ConfigLoader.GetBool(cfg, "prior") ?? prior;
                if (!WasProvided(parseResult, "--nn-url"))
                    nnUrl = ConfigLoader.GetString(cfg, "nnUrl") ?? nnUrl;
                if (!WasProvided(parseResult, "--placement-only"))
                    placementOnly = ConfigLoader.GetBool(cfg, "placementOnly") ?? placementOnly;
                if (!WasProvided(parseResult, "--greedy-seat"))
                    greedySeat = ConfigLoader.GetInt(cfg, "greedySeat") ?? greedySeat;
                if (!WasProvided(parseResult, "--parallelism"))
                    parallelism = ConfigLoader.GetInt(cfg, "parallelism") ?? parallelism;
                if (!WasProvided(parseResult, "--max-pending-evaluations"))
                    maxPendingEvaluations = ConfigLoader.GetInt(cfg, "maxPendingEvaluations") ?? maxPendingEvaluations;
                if (!WasProvided(parseResult, "--leaf-evaluation-timeout"))
                    leafEvaluationTimeoutMs = ConfigLoader.GetInt(cfg, "leafEvaluationTimeoutMs") ?? leafEvaluationTimeoutMs;
                if (!WasProvided(parseResult, "--drain-timeout"))
                    drainTimeoutMs = ConfigLoader.GetInt(cfg, "drainTimeoutMs") ?? drainTimeoutMs;
                maxErrorsPerGame = ConfigLoader.GetInt(cfg, "maxErrorsPerGame") ?? maxErrorsPerGame;
                maxErrorRatePerGame = ConfigLoader.GetDouble(cfg, "maxErrorRatePerGame") ?? maxErrorRatePerGame;
                minimumRequestsForRate = ConfigLoader.GetInt(cfg, "minimumRequestsForRate") ?? minimumRequestsForRate;
                discardGamesWithFallbacks = ConfigLoader.GetBool(cfg, "discardGamesWithFallbacks") ?? discardGamesWithFallbacks;
                maxDiscardedGames = ConfigLoader.GetInt(cfg, "maxDiscardedGames") ?? maxDiscardedGames;
                maxDiscardRate = ConfigLoader.GetDouble(cfg, "maxDiscardRate") ?? maxDiscardRate;
                minimumAttemptsForDiscardRate = ConfigLoader.GetInt(cfg, "minimumAttemptsForDiscardRate") ?? minimumAttemptsForDiscardRate;
                maxConsecutiveDiscards = ConfigLoader.GetInt(cfg, "maxConsecutiveDiscards") ?? maxConsecutiveDiscards;
                greedyPrior = ConfigLoader.GetBool(cfg, "greedyPrior") ?? greedyPrior;
                greedyPriorUniformMix = ConfigLoader.GetDouble(cfg, "greedyPriorUniformMix") ?? greedyPriorUniformMix;
                rootDirichletAlpha = ConfigLoader.GetDouble(cfg, "rootDirichletAlpha") ?? rootDirichletAlpha;
                rootDirichletEpsilon = ConfigLoader.GetDouble(cfg, "rootDirichletEpsilon") ?? rootDirichletEpsilon;
                visitTemperature = ConfigLoader.GetDouble(cfg, "visitTemperature") ?? visitTemperature;
                temperatureMoves = ConfigLoader.GetInt(cfg, "temperatureMoves") ?? temperatureMoves;
                if (!WasProvided(parseResult, "--verbosity", "-v") && !WasProvided(parseResult, "-q") && !WasProvided(parseResult, "--verbose"))
                    verbosity = ConfigLoader.GetString(cfg, "verbosity") ?? verbosity;
            }

            // Auto-enable placement-only mode when InitialPlacement export is selected.
            if (exportType == ExportType.InitialPlacement)
                placementOnly = true;

            // Auto-enable prior when --nn-url is explicitly provided.
            if (!prior && parseResult.Tokens.Any(t => t.Value == "--nn-url"))
                prior = true;;

            if (!double.IsFinite(rootDirichletAlpha) || rootDirichletAlpha <= 0
                || !double.IsFinite(rootDirichletEpsilon) || rootDirichletEpsilon is < 0 or > 1
                || !double.IsFinite(visitTemperature) || visitTemperature < 0
                || temperatureMoves < 0)
                throw new ArgumentException("Invalid self-play exploration configuration.");

            var options = new SimulationOptions
            {
                NumberOfGames = noOfGames,
                Seed = seed,
                Allocation = GameAllocation.Load(cfg),
                Oversample = cfg.ValueKind == JsonValueKind.Object
                    ? ConfigLoader.GetDouble(cfg, "oversample") ?? 1 : 1,
                NumberOfPlayers = noOfPlayers,
                MapConfig = mapConfig,
                ExportPath = export,
                ExportFormat = exportFormat,
                ExportType = exportType,
                Verbosity = verbosity ?? "normal",
                SearchTimeMs = searchTimeMs,
                PlacementSearchTimeMs = placementSearchTimeMs,
                MainGameSearchTimeMs = mainGameSearchTimeMs,
                MaxSimulations = maxSimulations,
                MaxRolloutDepth = maxRolloutDepth,
                ActionRolloutLimit = actionRolloutLimit,
                Symmetries = !noSymmetries,
                Prior = prior,
                NnUrl = nnUrl,
                PlacementOnly = placementOnly,
                GreedySeat = greedySeat,
                Parallelism = parallelism,
                MaxPendingEvaluations = maxPendingEvaluations,
                LeafEvaluationTimeoutMs = leafEvaluationTimeoutMs,
                DrainTimeoutMs = drainTimeoutMs,
                MaxErrorsPerGame = maxErrorsPerGame,
                MaxErrorRatePerGame = maxErrorRatePerGame,
                MinimumRequestsForRate = minimumRequestsForRate,
                DiscardGamesWithFallbacks = discardGamesWithFallbacks,
                MaxDiscardedGames = maxDiscardedGames,
                MaxDiscardRate = maxDiscardRate,
                MinimumAttemptsForDiscardRate = minimumAttemptsForDiscardRate,
                MaxConsecutiveDiscards = maxConsecutiveDiscards,
                GreedyPrior = greedyPrior,
                GreedyPriorUniformMix = greedyPriorUniformMix,
                RootDirichletAlpha = rootDirichletAlpha,
                RootDirichletEpsilon = rootDirichletEpsilon,
                VisitTemperature = visitTemperature,
                TemperatureMoves = temperatureMoves,
            };

            var runner = new SimulationRunner(options);
            return runner.Run();
        });

        return command;
    }

    private static string? ParseVerbosity(ParseResult parseResult, dynamic globals)
    {
        string? verbosity;
        if (parseResult.GetValue(globals.Quiet))
        {
            verbosity = "quiet";
        }
        else if (parseResult.GetValue(globals.Verbose))
        {
            verbosity = "verbose";
        }
        else
        {
            verbosity = parseResult.GetValue(globals.Verbosity) ?? "normal";
        }

        return verbosity;
    }

    private static Command CreateBenchmarkCommand(dynamic globals)
    {
        var noOfGamesOption = new Option<uint>("--games", "-g")
        {
            Description = "Number of games to run",
            DefaultValueFactory = _ => (uint)10_000,
        };
        var benchmarkParallelismOption = new Option<int>("--parallelism")
        {
            Description = "Maximum benchmark games run concurrently",
            DefaultValueFactory = _ => 0,
        };
        var progressIntervalOption = new Option<int>("--progress-interval")
        {
            Description = "Save resumable benchmark progress every N completed games (0 disables)",
            DefaultValueFactory = _ => 10,
        };

        var playersOption = new Option<string[]>("--ai")
        {
            Description = "AI for each player seat (e.g. --ai random greedy mcts nn). " +
                           "Available: random, greedy, mcts, nn, nn-placement, nn-main-game, nn-value, nn-value-placement, nn-value-main-game, nn-one-ply, nn-two-ply, nn-one-ply-placement, nn-one-ply-main-game, nn-one-ply-cover-setup, nn-one-ply-greedy-prior, server-mcts, server-mcts-nn",
            AllowMultipleArgumentsPerToken = true,
        };
        playersOption.DefaultValueFactory = _ => new[] { "random", "greedy" };

        var outputOption = new Option<FileInfo?>("--output", "-o")
        {
            Description = "Path to write JSON results file",
        };

        var searchTimeOption = new Option<int>("--search-time")
        {
            Description = "MCTS search time limit in milliseconds per decision",
            DefaultValueFactory = _ => 1000,
        };

        var maxSimulationsOption = new Option<int>("--max-simulations")
        {
            Description = "Maximum MCTS simulations per decision (default: unlimited, time-limited)",
            DefaultValueFactory = _ => int.MaxValue,
        };

        var maxRolloutDepthOption = new Option<int>("--max-rollout-depth")
        {
            Description = "Maximum rollout depth for MCTS simulations",
            DefaultValueFactory = _ => 500,
        };

        var nnUrlOption = new Option<string>("--nn-url")
        {
            Description = "Base URL of the NN inference server (e.g. http://localhost:8000)",
            DefaultValueFactory = _ => "http://localhost:8000",
        };
        var nnUrlsOption = new Option<string[]?>("--nn-urls")
        {
            Description = "NN inference URL for each configured AI",
            AllowMultipleArgumentsPerToken = true,
        };
        var playerLabelsOption = new Option<string[]?>("--player-labels")
        {
            Description = "Unique result label for each configured AI",
            AllowMultipleArgumentsPerToken = true,
        };

        var serverUrlOption = new Option<string>("--server-url")
        {
            Description = "Base URL of the Gimbur.Server (e.g. http://localhost:5123)",
            DefaultValueFactory = _ => "http://localhost:5123",
        };
        var serverModelIdsOption = new Option<string[]?>("--server-model-ids")
        {
            Description = "Configured action-server model ID per AI (default for server-mcts-nn: default)",
            AllowMultipleArgumentsPerToken = true,
        };
        var guidanceOption = new Option<string?>("--guidance-mode")
        {
            Description = "Neural MCTS guidance: combined, prior-only, or value-only",
        };

        var maxTurnsOption = new Option<int>("--max-turns")
        {
            Description = "Gameplay turn limit per benchmark game",
            DefaultValueFactory = _ => BenchmarkOptions.DefaultMaxTurns,
        };
        var maxActionsOption = new Option<int>("--max-actions")
        {
            Description = "Gameplay action limit per benchmark game",
            DefaultValueFactory = _ => BenchmarkOptions.DefaultMaxActions,
        };

        var command = new Command("benchmark", "Run AI-vs-AI games and compute win rates.")
        {
            noOfGamesOption,
            maxTurnsOption,
            maxActionsOption,
            benchmarkParallelismOption,
            progressIntervalOption,
            playersOption,
            outputOption,
            searchTimeOption,
            maxSimulationsOption,
            maxRolloutDepthOption,
            nnUrlOption,
            nnUrlsOption,
            playerLabelsOption,
            serverUrlOption,
            serverModelIdsOption,
            guidanceOption,
        };

        command.SetAction(parseResult =>
        {
            // ── Load config file if provided ─────────────────────────
            JsonElement cfg = default;
            FileInfo? configFile = parseResult.GetValue(globals.Config);
            if (configFile is not null)
                cfg = ConfigLoader.Load(configFile);

            uint noOfGames = parseResult.GetValue(noOfGamesOption);
            int parallelism = parseResult.GetValue(benchmarkParallelismOption);
            int progressInterval = parseResult.GetValue(progressIntervalOption);
            int seed = parseResult.GetValue(globals.Seed) ?? new Random().Next();
            string? mapConfig = parseResult.GetValue(globals.MapConfiguration);
            string? verbosity = ParseVerbosity(parseResult, globals);
            FileInfo? output = parseResult.GetValue(outputOption);
            string[] aiNames = parseResult.GetValue(playersOption)!;
            int searchTimeMs = parseResult.GetValue(searchTimeOption);
            int maxSimulations = parseResult.GetValue(maxSimulationsOption);
            int maxRolloutDepth = parseResult.GetValue(maxRolloutDepthOption);
            string nnUrl = parseResult.GetValue(nnUrlOption)!;
            string[]? nnUrls = parseResult.GetValue(nnUrlsOption);
            string[]? playerLabels = parseResult.GetValue(playerLabelsOption);
            string serverUrl = parseResult.GetValue(serverUrlOption)!;
            string[]? serverModelIds = parseResult.GetValue(serverModelIdsOption);
            var guidanceMode = parseResult.GetValue(guidanceOption);

            // ── Apply config file defaults for benchmark ─────────────
            if (cfg.ValueKind == JsonValueKind.Object)
            {
                if (!WasProvided(parseResult, "--games", "-g"))
                    noOfGames = ConfigLoader.GetUInt(cfg, "games") ?? noOfGames;
                if (!WasProvided(parseResult, "--parallelism"))
                    parallelism = ConfigLoader.GetInt(cfg, "parallelism") ?? parallelism;
                if (!WasProvided(parseResult, "--progress-interval"))
                    progressInterval = ConfigLoader.GetInt(cfg, "progressInterval") ?? progressInterval;
                if (!WasProvided(parseResult, "--seed"))
                    seed = ConfigLoader.GetInt(cfg, "seed") ?? seed;
                if (!WasProvided(parseResult, "--map-config"))
                    mapConfig = ConfigLoader.GetString(cfg, "mapConfig") ?? mapConfig;
                if (!WasProvided(parseResult, "--output", "-o"))
                {
                    var outputPath = ConfigLoader.GetString(cfg, "output");
                    if (outputPath is not null)
                        output = new FileInfo(outputPath);
                }
                if (!WasProvided(parseResult, "--ai"))
                {
                    var ai = ConfigLoader.GetStringArray(cfg, "ai");
                    if (ai is not null)
                        aiNames = ai;
                }
                if (!WasProvided(parseResult, "--search-time"))
                    searchTimeMs = ConfigLoader.GetInt(cfg, "searchTimeMs") ?? searchTimeMs;
                if (!WasProvided(parseResult, "--max-simulations"))
                    maxSimulations = ConfigLoader.GetInt(cfg, "maxSimulations") ?? maxSimulations;
                if (!WasProvided(parseResult, "--max-rollout-depth"))
                    maxRolloutDepth = ConfigLoader.GetInt(cfg, "maxRolloutDepth") ?? maxRolloutDepth;
                if (!WasProvided(parseResult, "--nn-url"))
                    nnUrl = ConfigLoader.GetString(cfg, "nnUrl") ?? nnUrl;
                if (!WasProvided(parseResult, "--nn-urls") && !WasProvided(parseResult, "--nn-url"))
                    nnUrls = ConfigLoader.GetStringArray(cfg, "nnUrls") ?? nnUrls;
                if (!WasProvided(parseResult, "--player-labels"))
                    playerLabels = ConfigLoader.GetStringArray(cfg, "playerLabels") ?? playerLabels;
                if (!WasProvided(parseResult, "--server-url"))
                    serverUrl = ConfigLoader.GetString(cfg, "serverUrl") ?? serverUrl;
                if (!WasProvided(parseResult, "--server-model-ids"))
                    serverModelIds = ConfigLoader.GetStringArray(cfg, "serverModelIds") ?? serverModelIds;
                if (!WasProvided(parseResult, "--guidance-mode"))
                    guidanceMode = ConfigLoader.GetString(cfg, "guidanceMode") ?? guidanceMode;
                if (!WasProvided(parseResult, "--verbosity", "-v") && !WasProvided(parseResult, "-q") && !WasProvided(parseResult, "--verbose"))
                    verbosity = ConfigLoader.GetString(cfg, "verbosity") ?? verbosity;
            }

            var aiKinds = new AiKind[aiNames.Length];
            for (var i = 0; i < aiNames.Length; i++)
            {
                if (!TryParseAiKind(aiNames[i], out var kind))
                {
                    Console.Error.WriteLine(
                        $"Unknown AI '{aiNames[i]}'. Available: {string.Join(", ", Enum.GetValues<AiKind>().Select(AiKindNames.Format))}");
                    return 2;
                }
                aiKinds[i] = kind;
            }

            if (aiKinds.Length < 2)
            {
                Console.Error.WriteLine("At least 2 AIs are required for a benchmark.");
                return 2;
            }
            if (!SearchGuidanceNames.TryParse(guidanceMode, out var guidance))
            {
                Console.Error.WriteLine($"Unsupported guidance mode '{guidanceMode}'.");
                return 2;
            }

            var maxTurns = parseResult.GetValue(maxTurnsOption);
            var maxActions = parseResult.GetValue(maxActionsOption);
            if (cfg.ValueKind == JsonValueKind.Object)
            {
                if (!WasProvided(parseResult, "--max-turns"))
                    maxTurns = ConfigLoader.GetInt(cfg, "maxTurns") ?? maxTurns;
                if (!WasProvided(parseResult, "--max-actions"))
                    maxActions = ConfigLoader.GetInt(cfg, "maxActions") ?? maxActions;
            }
            if (maxTurns <= 0 || maxActions <= 0)
            {
                Console.Error.WriteLine("Benchmark gameplay limits must be positive.");
                return 2;
            }

            var options = new BenchmarkOptions
            {
                NumberOfGames = noOfGames,
                MaxTurns = maxTurns,
                MaxActions = maxActions,
                Seed = seed,
                Allocation = GameAllocation.Load(cfg),
                MapConfig = mapConfig,
                SeatSchedule = BenchmarkSchedule.Load(cfg),
                EvidenceId = cfg.ValueKind == JsonValueKind.Object ? ConfigLoader.GetString(cfg, "evidenceId") : null,
                ModelDigests = BenchmarkModelEvidence.Load(cfg),
                Guidance = guidance,
                Verbosity = verbosity ?? "normal",
                Players = aiKinds,
                OutputPath = output,
                SearchTimeMs = searchTimeMs,
                MaxSimulations = maxSimulations,
                MaxRolloutDepth = maxRolloutDepth,
                NnUrl = nnUrl,
                NnUrls = nnUrls,
                PlayerLabels = playerLabels,
                ServerUrl = serverUrl,
                ServerModelIds = serverModelIds,
                Parallelism = parallelism,
                ProgressInterval = progressInterval,
            };

            try
            {
                BenchmarkRunner.ResolveNnUrls(options);
                BenchmarkRunner.ResolvePlayerLabels(options);
                BenchmarkRunner.ResolveServerModelIds(options);
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine(ex.Message);
                return 2;
            }

            var runner = new BenchmarkRunner(options);
            try
            {
                return runner.Run();
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or HttpRequestException or OperationCanceledException)
            {
                Console.Error.WriteLine(ex.Message);
                return 2;
            }
        });

        return command;
    }

    internal static bool TryParseAiKind(string name, out AiKind kind)
    {
        return Enum.TryParse(name.Replace("-", ""), ignoreCase: true, out kind);
    }

    /// <summary>
    /// Returns true if any of the given option names appear as tokens in the
    /// parse result, indicating the user explicitly provided the option on
    /// the command line.
    /// </summary>
    private static bool WasProvided(ParseResult parseResult, params string[] optionNames)
    {
        foreach (var token in parseResult.Tokens)
        {
            foreach (var name in optionNames)
            {
                if (token.Value == name) return true;
            }
        }

        return false;
    }
}
