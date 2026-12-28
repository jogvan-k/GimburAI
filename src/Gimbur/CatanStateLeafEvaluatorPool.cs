using System.Collections.Concurrent;

namespace Gimbur;

public static class CatanStateLeafEvaluatorPool
{
    private static readonly ConcurrentDictionary<string, Lazy<CatanStateLeafEvaluator>> Evaluators = new();

    public static CatanStateLeafEvaluator Get(string baseUrl) =>
        Evaluators.GetOrAdd(baseUrl.TrimEnd('/'), url => new Lazy<CatanStateLeafEvaluator>(
            () => new CatanStateLeafEvaluator(url))).Value;

    public static int Outstanding => Evaluators.Values.Where(value => value.IsValueCreated)
        .Select(value => value.Value.Diagnostics).Sum(metrics => metrics.Owned + metrics.Mailbox);
}
