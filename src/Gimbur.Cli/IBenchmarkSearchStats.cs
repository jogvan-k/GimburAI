namespace Gimbur.Cli;

internal interface IBenchmarkSearchStats
{
    int EvaluationFailures { get; }
    long SearchVisits { get; }
    IReadOnlyDictionary<int, int> SearchesByNewVisits { get; }
}
