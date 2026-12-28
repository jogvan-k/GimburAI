using System.Text.Json;
using System.Text.Json.Nodes;
using Gimbur.Cli;
using Gimbur.Commands;
using Kjarni;

namespace Gimbur.Rules.Tests;

[TestFixture]
internal sealed class GameAllocationTests
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    [Test]
    public void SimulationExtendsTheSameAllocationAndSkipsRejectedAttempts()
    {
        using var directory = new TemporaryDirectory();
        var output = Path.Combine(directory.Path, "games");
        var allocation = Games("training");
        var config = new
        {
            games = 1,
            players = 2,
            mapConfig = "mini",
            export = output,
            exportFormat = "json",
            exportType = "initialPlacement",
            searchTimeMs = 1000,
            maxSimulations = 2,
            maxRolloutDepth = 4,
            parallelism = 2,
            verbosity = "quiet",
            allocation,
        };

        Assert.That(Run(directory.Path, "simulate", config), Is.Zero);
        var original = Directory.GetFiles(output, "*.json").Single();
        var rejected = GameAllocation.ReadOutcome(original);
        Assert.That(rejected, Is.EqualTo(allocation[rejected.Attempt - 1]));
        var discardedDir = Directory.CreateDirectory(Path.Combine(output, "discarded"));
        var discarded = Path.Combine(discardedDir.FullName, Path.GetFileName(original));
        File.Move(original, discarded);

        Assert.That(Run(directory.Path, "simulate", config with { games = 2 }), Is.Zero);
        var accepted = Directory.GetFiles(output, "*.json").Select(GameAllocation.ReadOutcome).ToArray();
        Assert.That(accepted, Has.Length.EqualTo(2));
        Assert.That(accepted, Does.Not.Contain(rejected));
        Assert.That(GameAllocation.ReadOutcome(discarded), Is.EqualTo(rejected));

        Assert.That(Run(directory.Path, "simulate", config with { games = 2 }), Is.Zero);
        Assert.That(Directory.GetFiles(output, "*.json").Select(GameAllocation.ReadOutcome),
            Is.EquivalentTo(accepted));
    }

    [Test]
    public void BenchmarkResumesByGameIdAndReplacesARejectedAttempt()
    {
        using var directory = new TemporaryDirectory();
        var output = Path.Combine(directory.Path, "result.json");
        var allocation = Games("development-arena");
        var config = new
        {
            games = 2,
            ai = new[] { "random", "greedy" },
            mapConfig = "mini",
            output,
            parallelism = 2,
            verbosity = "quiet",
            allocation,
        };
        Assert.That(Run(directory.Path, "benchmark", config), Is.Zero);
        var rejected = allocation[0];
        var attemptsDir = output + ".attempts";
        var rejectedPath = Path.Combine(attemptsDir, $"{rejected.GameId}.json");
        File.WriteAllText(rejectedPath,
            JsonSerializer.Serialize(new BenchmarkAttempt(rejected, null, "fixture rejection"), JsonOptions));
        var retainedPath = Path.Combine(attemptsDir, $"{allocation[1].GameId}.json");
        var retained = File.ReadAllText(retainedPath);
        File.Delete(output);

        Assert.That(Run(directory.Path, "benchmark", config), Is.Zero);
        Assert.That(File.ReadAllText(retainedPath), Is.EqualTo(retained));
        using var result = JsonDocument.Parse(File.ReadAllText(output));
        var outcomes = result.RootElement.GetProperty("games").EnumerateArray()
            .Select(game => game.GetProperty("allocation").Deserialize<GameAllocation>(JsonOptions));
        Assert.That(outcomes, Is.EqualTo(allocation[1..3]));
    }

    [TestCase("small", 3, 2088979885)]
    [TestCase("standard", 4, 410825080)]
    public void MatchedBenchmarkResumesTheSameRosterAndEvidence(string map, int seats, int seed)
    {
        using var directory = new TemporaryDirectory();
        var output = Path.Combine(directory.Path, "matched.json");
        var board = Games("confirmatory-arena")[0];
        var allocation = Enumerable.Range(0, seats * 2).Select(slot => board with
        {
            Attempt = slot + 1,
            GameId = $"{board.GameId}-{slot}",
            BoardId = board.GameId,
            SetupSeed = seed,
        }).ToArray();
        var seatSchedule = allocation.Select(game =>
        {
            var slot = game.Attempt - 1;
            var roster = Enumerable.Range(2, seats - 1).ToList();
            roster.Insert(slot / 2, slot % 2);
            return roster.ToArray();
        }).ToArray();
        var labels = Enumerable.Range(0, seats + 1).Select(index => $"competitor-{index}").ToArray();
        var config = new
        {
            games = allocation.Length,
            ai = labels.Select(_ => "greedy").ToArray(),
            mapConfig = map,
            output,
            allocation,
            seatSchedule,
            playerLabels = labels,
            evidenceId = "frozen",
            parallelism = 2,
            verbosity = "quiet",
        };

        Assert.That(Run(directory.Path, "benchmark", config), Is.Zero);
        var attemptsDir = output + ".attempts";
        var original = File.ReadAllText(Path.Combine(attemptsDir, $"{allocation[0].GameId}.json"));
        Assert.That(Run(directory.Path, "benchmark", config), Is.Zero);
        Assert.That(File.ReadAllText(Path.Combine(attemptsDir, $"{allocation[0].GameId}.json")),
            Is.EqualTo(original));
        using var result = JsonDocument.Parse(File.ReadAllText(output));
        var games = result.RootElement.GetProperty("games").EnumerateArray().ToArray();
        Assert.That(games, Has.Length.EqualTo(2 * seats));
        Assert.That(games.Select(game => game.GetProperty("setupFamily").GetString()).Distinct().Count(),
            Is.EqualTo(1));
        for (var index = 0; index < games.Length; index++)
        {
            Assert.That(games[index].GetProperty("seatLabels").Deserialize<string[]>(),
                Is.EqualTo(seatSchedule[index].Select(seat => labels[seat])));
        }
        Assert.That(Run(directory.Path, "benchmark", config with { evidenceId = "changed" }), Is.Not.Zero);
    }

    [Test]
    public void FixedVisitSelfPlayReproducesActionsAndOutcomesAcrossParallelism()
    {
        using var directory = new TemporaryDirectory();
        var allocation = Games("training");
        var config = new
        {
            games = 2,
            players = 2,
            mapConfig = "mini",
            export = Path.Combine(directory.Path, "serial"),
            exportFormat = "json",
            searchTimeMs = 60_000,
            maxSimulations = 3,
            maxRolloutDepth = 4,
            greedyPrior = true,
            rootDirichletEpsilon = 0.25,
            visitTemperature = 1.0,
            temperatureMoves = 30,
            parallelism = 1,
            verbosity = "quiet",
            allocation,
        };
        var parallel = config with { export = Path.Combine(directory.Path, "parallel"), parallelism = 2 };
        Assert.That(Run(directory.Path, "simulate", config), Is.Zero);
        Assert.That(Run(directory.Path, "simulate", parallel), Is.Zero);

        foreach (var game in allocation.Take(config.games))
        {
            var serialTrace = ReadTrace(config.export, game.GameId);
            var parallelTrace = ReadTrace(parallel.export, game.GameId);
            Assert.That(serialTrace["states"]!.AsArray().Count, Is.GreaterThan(8));
            Assert.That(JsonNode.DeepEquals(serialTrace, parallelTrace), Is.True, game.GameId);
            ReplayTrace(serialTrace, game.SetupSeed);
        }
        Assert.That(RootCommandFactory.Create().Parse(["replay", "--data", config.export, "--games", "2"])
            .Invoke(), Is.Zero);
    }

    private static void ReplayTrace(JsonNode game, int seed)
    {
        var streams = new CatanGameRandom(seed);
        var state = new CatanState(GameConfig.Mini, 2, streams.Setup);
        Assert.That(state.SerializeBoard(), Is.EqualTo(game["board"]!["serialized"]!.GetValue<string>()));
        foreach (var entry in game["states"]!.AsArray())
        {
            var recorded = entry!.AsObject();
            // Comparing serialized successors also checks their stable content hashes.
            Assert.That(state.SerializeStateOnly(), Is.EqualTo(recorded["serializedState"]!.GetValue<string>()));
            var legal = state.Actions().Select(action => action switch
            {
                CoreAction.Deterministic deterministic => (CatanAction)deterministic.Item,
                CoreAction.Stochastic stochastic => (CatanAction)stochastic.Item,
                _ => throw new InvalidOperationException("Unexpected action"),
            }).ToArray();
            var actions = recorded["actions"]!.AsArray();
            Assert.That(legal.Select(SimulationRunner.DescribeAction),
                Is.EqualTo(actions.Select(action => action!["action"]!.GetValue<string>())));
            var selected = actions.SingleOrDefault(action => action!["selected"]!.GetValue<bool>());
            if (selected is null)
            {
                Assert.That(state.WinnerPlayer, Is.GreaterThan(0));
                break;
            }
            state = legal[actions.IndexOf(selected)].Sample(streams.Environment, out var chance);
            if (chance is int index)
                Assert.That(selected["outcomes"]![index]!["selected"]!.GetValue<bool>(), Is.True);
        }
        Assert.That(state.WinnerPlayer, Is.EqualTo(game["winner"]!.GetValue<int>()));
    }

    private static JsonNode ReadTrace(string directory, string gameId)
    {
        var game = JsonNode.Parse(File.ReadAllText(Path.Combine(directory, $"{gameId}.json")))!.AsObject();
        game.Remove("acceptedIndex");
        foreach (var state in game["states"]!.AsArray())
            state!.AsObject().Remove("elapsedMs");
        return game;
    }

    private static GameAllocation[] Games(string split)
    {
        var run = Guid.NewGuid().ToString("N");
        return Enumerable.Range(1, 8)
            .Select(attempt => new GameAllocation(run, split, 0, "fixture", attempt, $"{run}-{attempt}", attempt * 71))
            .ToArray();
    }

    private static int Run(string directory, string command, object config)
    {
        var path = Path.Combine(directory, "cli-config.json");
        File.WriteAllText(path, JsonSerializer.Serialize(config, JsonOptions));
        return RootCommandFactory.Create().Parse([command, "--config", path]).Invoke();
    }

    private sealed class TemporaryDirectory : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("gimbur-allocation-").FullName;

        public void Dispose() => Directory.Delete(Path, recursive: true);
    }
}
