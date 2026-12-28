namespace Gimbur.Rules;

internal static class ResourceBank
{
    // Purchases and discards return cards by removing them from hands. Transfers
    // between hands leave this balance unchanged, so no separate bank state is needed.
    public static int Available(int[,] hands, int resourceIndex, int supply)
    {
        var available = supply;
        for (var player = 1; player < hands.GetLength(0); player++)
            available -= hands[player, resourceIndex];
        // Legacy snapshots may have exceeded the supply. Do not issue more cards
        // until the excess has returned through ordinary play.
        return Math.Max(0, available);
    }
}
