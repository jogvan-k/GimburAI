namespace Gimbur.Rules;

internal static class ResourceProduction
{
    public static void Distribute(Board board, int roll, int[,] hands, int supply)
    {
        var seats = hands.GetLength(0);
        var resources = hands.GetLength(1);
        Span<int> claims = stackalloc int[seats * resources];
        claims.Clear();
        foreach (var (player, resource, amount) in Claims(board, roll))
            claims[((int)resource - 1) * seats + player] += amount;

        for (var resource = 0; resource < resources; resource++)
        {
            var demand = 0;
            var recipients = 0;
            var lastRecipient = 0;
            for (var player = 1; player < seats; player++)
            {
                var claim = claims[resource * seats + player];
                if (claim == 0)
                    continue;
                demand += claim;
                recipients++;
                lastRecipient = player;
            }
            if (demand == 0)
                continue;

            var available = ResourceBank.Available(hands, resource, supply);
            if (available >= demand)
            {
                for (var player = 1; player < seats; player++)
                    hands[player, resource] += claims[resource * seats + player];
            }
            else if (recipients == 1)
            {
                // A sole claimant receives any cards left; competing claims all go unpaid.
                hands[lastRecipient, resource] += available;
            }
        }
    }

    private static IEnumerable<(int Player, ResourceType Resource, int Amount)> Claims(Board board, int roll)
    {
        foreach (var tile in board.TilesForRoll(roll))
        {
            var resource = board.TileResource(tile);
            if (resource == ResourceType.Desert)
                continue;

            foreach (var vertex in board.Topology.TileVertices[tile])
            {
                var building = board.VertexOccupancy[vertex];
                if (!building.IsEmpty)
                    yield return (building.Player, resource, building.Building == BuildingType.City ? 2 : 1);
            }
        }
    }
}
