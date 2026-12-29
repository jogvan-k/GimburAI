using System.Text.Json;

namespace Gimbur.Cli;

internal sealed record BenchmarkAttempt(GameAllocation Allocation, BenchmarkGameResult? Result, string? Error);

internal sealed class BenchmarkAttemptStore : IDisposable
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    private readonly string _directory;
    private readonly FileStream _outputLock;

    public BenchmarkAttemptStore(string directory, object configuration, int maxTurns, int maxActions)
    {
        _directory = directory;
        _outputLock = GameAllocation.LockOutput(directory);
        try
        {
            var path = Path.Combine(directory, ".config.json");
            var settings = JsonSerializer.SerializeToNode(configuration, JsonOptions)!.AsObject();
            if (maxTurns != BenchmarkOptions.DefaultMaxTurns)
                settings["maxTurns"] = maxTurns;
            if (maxActions != BenchmarkOptions.DefaultMaxActions)
                settings["maxActions"] = maxActions;
            var json = settings.ToJsonString(JsonOptions);
            if (!File.Exists(path))
                GameAllocation.WriteAtomic(path, json);
            else if (File.ReadAllText(path) != json)
                throw new InvalidDataException($"Benchmark configuration changed for {directory}.");
        }
        catch
        {
            _outputLock.Dispose();
            throw;
        }
    }

    public IEnumerable<BenchmarkAttempt> ReadAll()
    {
        foreach (var path in Directory.EnumerateFiles(_directory, "*.json"))
        {
            if (Path.GetFileName(path) == ".config.json")
                continue;
            var attempt = JsonSerializer.Deserialize<BenchmarkAttempt>(File.ReadAllText(path), JsonOptions);
            if (attempt is null || attempt.Allocation is not { } game
                || Path.GetFileNameWithoutExtension(path) != game.GameId
                || (attempt.Result is null) == (attempt.Error is null)
                || attempt.Result is { } result && (result.Allocation != game
                    || result.GameNumber != game.Attempt || result.Seed != game.SetupSeed))
                throw new InvalidDataException($"Invalid benchmark attempt in {path}.");
            yield return attempt;
        }
    }

    public void Save(GameAllocation game, BenchmarkGameResult? result, string? error) =>
        GameAllocation.WriteAtomic(Path.Combine(_directory, $"{game.GameId}.json"),
            JsonSerializer.Serialize(new BenchmarkAttempt(game, result, error), JsonOptions));

    public void Dispose() => _outputLock.Dispose();
}
