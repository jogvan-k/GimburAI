using Gimbur;

namespace Gimbur.Cli;

internal sealed record GameOutcome(string Kind, double[]? Utilities)
{
    public const string Draw = "draw";
    public const string Timeout = "timeout";
    public const string Invalid = "invalid";

    public static GameOutcome AfterPlay(CatanState state, bool limitReached)
    {
        if (state.WinnerPlayer > 0)
            return new GameOutcome("win", state.TerminalUtilities());
        // Catan has no rule draw. The limits here are runner limits.
        return new GameOutcome(limitReached ? Timeout : Invalid, null);
    }
}
