namespace Gimbur.Cli;

internal record SetupSearchCoverage(int LegalActions, int VisitedActions);

internal interface IBenchmarkSearchStats
{
    int EvaluationFailures { get; }
    long SearchVisits { get; }
    IReadOnlyDictionary<int, int> SearchesByNewVisits { get; }
    IReadOnlyList<SetupSearchCoverage> SetupCoverage => [];
}
