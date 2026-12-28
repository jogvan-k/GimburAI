using System.Text.Json;
using Gimbur.Rules;
using Kjarni;

namespace Gimbur.Cli;

internal static class RecordedGameReplay
{
    public static (int Games, int Moves) Verify(DirectoryInfo directory, int count)
    {
        if (count <= 0)
            throw new ArgumentOutOfRangeException(nameof(count));
        var inputs = directory.EnumerateFiles("*.json")
            .OrderBy(file => file.Name, StringComparer.Ordinal)
            .Take(count).ToArray();
        if (inputs.Length != count)
            throw new InvalidDataException($"Only {inputs.Length}/{count} replay files are available.");
        return (inputs.Length, inputs.Sum(VerifyGame));
    }

    private static int VerifyGame(FileInfo input)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(input.FullName));
        var game = doc.RootElement;
        if (game.GetProperty("rulesId").GetString() != GameConfig.RulesId)
            throw new InvalidDataException($"Incompatible replay rules at {input.FullName}.");
        var config = game.GetProperty("map").GetString()?.ToLowerInvariant() switch
        {
            "mini" or "m" => GameConfig.Mini,
            "small" or "sm" => GameConfig.Small,
            "standard" or "s" => GameConfig.Standard,
            _ => throw new InvalidDataException($"Unknown replay map at {input.FullName}."),
        };
        var streams = new CatanGameRandom(game.GetProperty("seed").GetInt32());
        var state = new CatanState(config, game.GetProperty("players").GetInt32(), streams.Setup);
        if (state.SerializeBoard() != game.GetProperty("board").GetProperty("serialized").GetString())
            throw new InvalidDataException($"Setup does not match seed at {input.FullName}.");

        var moves = 0;
        foreach (var row in game.GetProperty("states").EnumerateArray())
        {
            var mismatch = $"Replay divergence after {moves} moves at {input.FullName}";
            if (state.SerializeStateOnly() != row.GetProperty("serializedState").GetString()
                || state.CurrentPlayer != row.GetProperty("playerTurn").GetInt32()
                || state.TurnNumber != row.GetProperty("turnNumber").GetInt32())
                throw new InvalidDataException($"{mismatch}: decision state differs.");

            var actual = state.Actions().Select(action => action switch
            {
                CoreAction.Deterministic deterministic => (CatanAction)deterministic.Item,
                CoreAction.Stochastic stochastic => (CatanAction)stochastic.Item,
                _ => throw new InvalidOperationException("Unknown replay action."),
            }).ToArray();
            var recorded = row.GetProperty("actions").EnumerateArray().ToArray();
            if (!actual.Select(SimulationRunner.DescribeAction).SequenceEqual(
                recorded.Select(item => item.GetProperty("action").GetString())))
                throw new InvalidDataException($"{mismatch}: legal actions differ.");
            if (actual.Length == 0)
                continue;

            var selected = Array.FindIndex(recorded, item => item.GetProperty("selected").GetBoolean());
            if (selected < 0 || recorded.Count(item => item.GetProperty("selected").GetBoolean()) != 1)
                throw new InvalidDataException($"{mismatch}: expected exactly one selected action.");
            state = actual[selected].Sample(streams.Environment, out var outcome);
            if (outcome is int index)
            {
                var outcomes = recorded[selected].GetProperty("outcomes");
                if (index >= outcomes.GetArrayLength() || !outcomes[index].GetProperty("selected").GetBoolean())
                    throw new InvalidDataException($"{mismatch}: sampled outcome differs.");
            }
            moves++;
        }

        if (state.WinnerPlayer != game.GetProperty("winner").GetInt32()
            || state.TurnNumber != game.GetProperty("turns").GetInt32() || moves == 0)
            throw new InvalidDataException($"Final replay result differs at {input.FullName}.");
        return moves;
    }
}
