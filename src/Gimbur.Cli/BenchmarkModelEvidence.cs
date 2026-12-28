using System.Text.Json;

namespace Gimbur.Cli;

internal sealed class BenchmarkModelEvidence(IReadOnlyDictionary<string, string> expected) : IDisposable
{
    private readonly HttpClient _client = new() { Timeout = TimeSpan.FromSeconds(2) };

    public static Dictionary<string, string>? Load(JsonElement config) =>
        config.ValueKind == JsonValueKind.Object && config.TryGetProperty("modelDigests", out var digests)
            ? digests.Deserialize<Dictionary<string, string>>()
            : null;

    public void Verify()
    {
        foreach (var (url, digest) in expected)
        {
            var payload = _client.GetStringAsync(url.TrimEnd('/') + "/metadata").GetAwaiter().GetResult();
            using var model = JsonDocument.Parse(payload);
            if (!model.RootElement.TryGetProperty("checkpoint_sha256", out var sha256)
                || sha256.GetString() != digest)
                throw new InvalidDataException($"Served checkpoint identity changed at {url}.");
        }
    }

    public void Dispose() => _client.Dispose();
}
