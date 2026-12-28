namespace Gimbur.Rules;

internal static class AwardRules
{
    // Scores are indexed by the 1-based seat, with slot zero unused.
    public static int Owner(int[] scores, int threshold, int incumbent)
    {
        var best = scores.Max();
        if (best < threshold)
            return 0;

        var leaders = Enumerable.Range(1, scores.Length - 1).Where(seat => scores[seat] == best).ToArray();
        if (leaders.Length == 1)
            return leaders[0];
        return leaders.Contains(incumbent) ? incumbent : 0;
    }

    public static int LongestRoad(Board board, int player)
    {
        var best = 0;
        for (var edge = 0; edge < board.Topology.EdgeCount; edge++)
        {
            if (board.EdgeOccupancy[edge].Player != player)
                continue;
            var (a, b) = board.Topology.Edges[edge];
            var used = new HashSet<int> { edge };
            best = Math.Max(best, 1 + FollowRoad(board, player, b, used));
            best = Math.Max(best, 1 + FollowRoad(board, player, a, used));
        }
        return best;
    }

    private static int FollowRoad(Board board, int player, int vertex, HashSet<int> used)
    {
        var building = board.VertexOccupancy[vertex];
        if (!building.IsEmpty && building.Player != player)
            return 0;

        var best = 0;
        foreach (var edge in board.Topology.VertexEdges[vertex])
        {
            if (board.EdgeOccupancy[edge].Player != player || !used.Add(edge))
                continue;
            var (a, b) = board.Topology.Edges[edge];
            best = Math.Max(best, 1 + FollowRoad(board, player, vertex == a ? b : a, used));
            used.Remove(edge);
        }
        return best;
    }
}
