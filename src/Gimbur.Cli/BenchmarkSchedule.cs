using System.Text.Json;

namespace Gimbur.Cli;

internal static class BenchmarkSchedule
{
    public static int[][]? Load(JsonElement config) =>
        config.ValueKind == JsonValueKind.Object && config.TryGetProperty("seatSchedule", out var schedule)
            ? schedule.Deserialize<int[][]>() ?? throw new InvalidDataException("Seat schedule cannot be null.")
            : null;

    public static int Validate(BenchmarkOptions options)
    {
        if (options.SeatSchedule is not { } schedule)
        {
            if (options.Allocation?.Any(game => game.BoardId is not null) == true)
                throw new InvalidDataException("Matched games require an explicit seat schedule.");
            return options.Players.Length;
        }

        if (schedule.Length == 0 || schedule.Length != options.NumberOfGames
            || options.Allocation?.Length != schedule.Length
            || options.Allocation.Any(game => game.BoardId is null))
            throw new InvalidDataException("Seat schedule must cover exactly the allocated matched games.");
        var seatCount = schedule[0]?.Length ?? 0;
        if (seatCount is < 2 or > 4 || schedule.Any(seats => seats is null || seats.Length != seatCount
            || seats.Distinct().Count() != seatCount || seats.Any(index => index < 0 || index >= options.Players.Length)))
            throw new InvalidDataException("Invalid or duplicate competitor in the seat schedule.");
        return seatCount;
    }
}
