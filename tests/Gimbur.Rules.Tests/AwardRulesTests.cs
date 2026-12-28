namespace Gimbur.Rules.Tests;

[TestFixture]
internal sealed class AwardRulesTests
{
    [Test]
    public void SettlementCutsAnOpponentsRouteAndRemovesTheAward()
    {
        var config = GameConfig.Mini;
        var state = new CatanState(config, 2, new Random(7));
        var (vertices, edges) = CentralRing(state.Board.Topology);
        foreach (var edge in edges.Take(4))
            state.Board.EdgeOccupancy[edge] = new EdgeOccupancy(2);
        var cut = vertices[2];
        var joiningEdge = state.Board.Topology.VertexEdges[cut].Single(edge => !edges.Contains(edge));
        state.Board.EdgeOccupancy[joiningEdge] = new EdgeOccupancy(1);

        var sections = state.SerializeHumanReadable().Split('|');
        sections[3] = $"-{StateToken.EncodeTurnStage(TurnStage.PlaceSettlementCommitted)}";
        sections[4] = "+_";
        state = CatanState.DeserializeHumanReadable(config, 2, string.Join('|', sections));
        Assert.That(AwardRules.LongestRoad(state.Board, 2), Is.EqualTo(4));
        Assert.That(state.LongestRoadOwner, Is.EqualTo(2));

        var next = (CatanState)new PlaceSettlementAction(state, cut).DoCoreAction();
        Assert.Multiple(() =>
        {
            Assert.That(AwardRules.LongestRoad(next.Board, 2), Is.EqualTo(2));
            Assert.That(next.LongestRoadOwner, Is.Zero);
            Assert.That(next.WinnerPlayer, Is.Zero);
        });
    }

    [Test]
    public void CourseThroughALoopAndSpurUsesEachEdgeOnlyOnce()
    {
        var state = new CatanState(GameConfig.Mini, 2, new Random(7));
        var (vertices, edges) = CentralRing(state.Board.Topology);
        foreach (var edge in edges)
            state.Board.EdgeOccupancy[edge] = new EdgeOccupancy(2);
        Assert.That(AwardRules.LongestRoad(state.Board, 2), Is.EqualTo(6));

        var spur = state.Board.Topology.VertexEdges[vertices[0]].Single(edge => !edges.Contains(edge));
        state.Board.EdgeOccupancy[spur] = new EdgeOccupancy(2);
        Assert.That(AwardRules.LongestRoad(state.Board, 2), Is.EqualTo(7));
    }

    [TestCase(0, 0)]
    [TestCase(1, 1)]
    [TestCase(2, 2)]
    [TestCase(3, 0)]
    public void TopScoreTieKeepsOnlyAnIncumbentAmongTheLeaders(int incumbent, int expected)
    {
        Assert.That(AwardRules.Owner([0, 5, 5, 4], 5, incumbent), Is.EqualTo(expected));
    }

    private static (int[] Vertices, int[] Edges) CentralRing(BoardTopology topology)
    {
        var ring = topology.TileVertices
            .Single(vertices => vertices.All(vertex => topology.VertexEdges[vertex].Length == 3));
        var vertices = new int[ring.Length];
        var edges = new int[ring.Length];
        var current = ring[0];
        var previous = -1;
        for (var i = 0; i < ring.Length; i++)
        {
            vertices[i] = current;
            var edge = topology.VertexEdges[current].First(candidate =>
            {
                var (a, b) = topology.Edges[candidate];
                return candidate != previous && ring.Contains(a) && ring.Contains(b);
            });
            edges[i] = edge;
            var (first, second) = topology.Edges[edge];
            current = first == current ? second : first;
            previous = edge;
        }
        return (vertices, edges);
    }
}
