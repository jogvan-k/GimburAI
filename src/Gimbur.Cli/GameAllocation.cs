using System.Text.Json;
using System.Text.Json.Serialization;

namespace Gimbur.Cli;

internal sealed record GameAllocation(
    string RunId, string Split, int Generation, string Scope, int Attempt, string GameId, int SetupSeed,
    string? BoardId = null)
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static GameAllocation[]? Load(JsonElement config)
    {
        if (config.ValueKind != JsonValueKind.Object || !config.TryGetProperty("allocation", out var value))
            return null;

        var games = value.Deserialize<GameAllocation[]>(JsonOptions);
        if (games is null || games.Length == 0)
            throw new InvalidDataException("Game allocation must contain at least one attempt.");

        var first = games[0];
        var ids = new HashSet<string>();
        var seeds = new Dictionary<int, string?>();
        var boards = new Dictionary<string, int>();
        for (var i = 0; i < games.Length; i++)
        {
            var game = games[i];
            if (game is null || !Guid.TryParseExact(game.RunId, "N", out _)
                || !ValidId(game)
                || game.RunId != first.RunId || game.Split != first.Split
                || game.Generation != first.Generation || game.Scope != first.Scope
                || game.Attempt != i + 1 || game.SetupSeed is < 0 or int.MaxValue
                || !ids.Add(game.GameId))
                throw new InvalidDataException($"Invalid or duplicate game allocation at attempt {i + 1}.");
            if (seeds.TryGetValue(game.SetupSeed, out var pairedBoard)
                && (game.BoardId is null || pairedBoard != game.BoardId))
                throw new InvalidDataException($"Seed reuse without a shared board at attempt {i + 1}.");
            seeds[game.SetupSeed] = game.BoardId;
            if (game.BoardId is { } board)
            {
                if (boards.TryGetValue(board, out var seed) && seed != game.SetupSeed)
                    throw new InvalidDataException($"Setup seed changed for matched board {board}.");
                boards[board] = game.SetupSeed;
            }
        }
        return games;
    }

    private static bool ValidId(GameAllocation game)
    {
        var runPrefix = game.RunId + "-";
        var board = game.BoardId ?? game.GameId;
        if (board is null || !board.StartsWith(runPrefix, StringComparison.Ordinal)
            || !uint.TryParse(board.AsSpan(runPrefix.Length), out _))
            return false;
        if (game.BoardId is null)
            return true;
        var boardPrefix = board + "-";
        return game.Split is "development-arena" or "confirmatory-arena"
            && game.GameId is not null && game.GameId.StartsWith(boardPrefix, StringComparison.Ordinal)
            && uint.TryParse(game.GameId.AsSpan(boardPrefix.Length), out _);
    }

    public static FileStream LockOutput(string directory)
    {
        Directory.CreateDirectory(directory);
        // Keep the lock file in place; unlinking it can create two independent locks.
        return File.Open(Path.Combine(directory, ".allocation.lock"), FileMode.OpenOrCreate,
            FileAccess.ReadWrite, FileShare.None);
    }

    public static void WriteAtomic(string path, string content, bool overwrite = false)
    {
        var temporary = $"{path}.{Guid.NewGuid():N}.tmp";
        try
        {
            File.WriteAllText(temporary, content);
            File.Move(temporary, path, overwrite);
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    public string SerializeOutcome(string gameJson, int? acceptedIndex)
    {
        var game = System.Text.Json.Nodes.JsonNode.Parse(gameJson)!.AsObject();
        game["allocation"] = JsonSerializer.SerializeToNode(this, JsonOptions);
        if (acceptedIndex is int index)
            game["acceptedIndex"] = index;
        return game.ToJsonString(JsonOptions);
    }

    public static GameAllocation ReadOutcome(string path) => ReadOutcome(path, out _);

    public static GameAllocation ReadOutcome(string path, out int? acceptedIndex)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        if (!doc.RootElement.TryGetProperty("allocation", out var allocation)
            || allocation.Deserialize<GameAllocation>(JsonOptions) is not { } game
            || Path.GetFileNameWithoutExtension(path) != game.GameId
            || !doc.RootElement.TryGetProperty("seed", out var seed)
            || seed.GetInt32() != game.SetupSeed)
            throw new InvalidDataException($"Missing or inconsistent game allocation in {path}.");
        acceptedIndex = doc.RootElement.TryGetProperty("acceptedIndex", out var index)
            ? index.GetInt32()
            : null;
        return game;
    }
}
