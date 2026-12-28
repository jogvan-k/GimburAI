namespace Gimbur;

public enum SearchGuidance
{
    Combined,
    PriorOnly,
    ValueOnly,
}

public static class SearchGuidanceNames
{
    public static bool TryParse(string? name, out SearchGuidance guidance)
    {
        var parsed = name?.ToLowerInvariant() switch
        {
            null or "combined" => SearchGuidance.Combined,
            "prior-only" => SearchGuidance.PriorOnly,
            "value-only" => SearchGuidance.ValueOnly,
            _ => (SearchGuidance?)null,
        };
        guidance = parsed.GetValueOrDefault();
        return parsed.HasValue;
    }

    public static string Format(SearchGuidance guidance) => guidance switch
    {
        SearchGuidance.Combined => "combined",
        SearchGuidance.PriorOnly => "prior-only",
        SearchGuidance.ValueOnly => "value-only",
        _ => throw new ArgumentOutOfRangeException(nameof(guidance)),
    };
}
