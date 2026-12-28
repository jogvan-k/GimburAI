namespace Gimbur.Rules;

internal static class ChanceRules
{
    public static ReadOnlySpan<int> DiceWeights => [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];

    public static IEnumerable<(int Card, int Weight)> Cards(int types, Func<int, int> count)
    {
        for (var card = 0; card < types; card++)
        {
            var weight = count(card);
            if (weight > 0)
                yield return (card, weight);
        }
    }
}
