using System.Collections.Concurrent;
namespace Gimbur;

/// <summary>
/// Process-wide pool of long-lived <see cref="PriorClient"/> instances keyed by
/// the inference server URL. Reusing clients across <c>/choose-action</c> requests keeps the
/// background polling thread warm so prior responses arrive in time to influence
/// MCTS search, instead of being created and torn down per request.
/// </summary>
public static class PriorClientPool
{
    private static readonly ConcurrentDictionary<(string Url, bool Values), Lazy<PriorClient>> _clients = new();

    public static int Outstanding => _clients.Values.Where(value => value.IsValueCreated)
        .Select(value => value.Value.Diagnostics).Sum(metrics => metrics.Pending + metrics.Completed);

    /// <summary>
    /// Get or create a pooled <see cref="PriorClient"/> for the given configuration.
    /// The returned client is owned by the pool and MUST NOT be disposed by the caller.
    /// </summary>
    public static PriorClient Get(string nnUrl, bool includeValues = true)
    {
        var normalized = nnUrl.TrimEnd('/');
        return _clients.GetOrAdd((normalized, includeValues), key => new Lazy<PriorClient>(
            () => new PriorClient(key.Url, pooled: true, includeValues: key.Values))).Value;
    }
}
