using Kjarni;

namespace Gimbur.Rules.Tests;

[TestFixture]
internal sealed class ResourceBankTests
{
    [Test]
    public void CurrentPresetsBoundSingleDigitWireCounts()
    {
        Assert.That(CrockfordBase32.Decode(CrockfordBase32.Encode(31)), Is.EqualTo(31));
        Assert.That(() => CrockfordBase32.Encode(32), Throws.TypeOf<ArgumentOutOfRangeException>());
        foreach (var config in new[] { GameConfig.Mini, GameConfig.Small, GameConfig.Standard })
        {
            Assert.That(config.ResourceCardsPerType, Is.LessThanOrEqualTo(31));
            Assert.That(config.DevCardCounts.Values.Max(), Is.LessThanOrEqualTo(31));
            Assert.That(config.Map.Topology.TileCount - 1, Is.LessThanOrEqualTo(31));
            Assert.That(config.ResourceCardsPerType * CatanState.ResourceCount / 2,
                Is.LessThan(32 * 32));
        }
    }

    [TestCase("mini", 2)]
    [TestCase("small", 2)]
    [TestCase("small", 3)]
    [TestCase("standard", 3)]
    [TestCase("standard", 4)]
    public void ASeededGamePreservesResourceSupplyThroughLegalTransitions(string map, int seats)
    {
        var config = map switch
        {
            "mini" => GameConfig.Mini,
            "small" => GameConfig.Small,
            _ => GameConfig.Standard,
        };
        var streams = new CatanGameRandom(2718);
        var state = new CatanState(config, seats, streams.Setup);
        AssertConserved(state);
        for (var step = 0; step < 500 && state.WinnerPlayer == 0; step++)
        {
            var actions = state.Actions();
            Assert.That(actions, Is.Not.Empty, $"stage {state.Stage}");
            var selected = actions[streams.Exploration.Next(actions.Length)];
            var action = selected is CoreAction.Deterministic deterministic
                ? (CatanAction)deterministic.Item
                : (CatanAction)((CoreAction.Stochastic)selected).Item;
            state = action.Sample(streams.Environment);
            AssertConserved(state);
        }
    }

    [Test]
    public void AFullStandardHandRoundTripsADiscardCountAbove31()
    {
        var config = GameConfig.Standard;
        var sections = new CatanState(config, 4, new Random(7)).SerializeHumanReadable().Split('|');
        sections[3] = $"-{StateToken.EncodeTurnStage(TurnStage.PreRoll)}";
        var state = CatanState.DeserializeHumanReadable(config, 4, string.Join('|', sections));
        for (var index = 0; index < CatanState.ResourceCount; index++)
            state._resources[1, index] = config.ResourceCardsPerType;

        var discard = (CatanState)new RollDiceAction(state).Outcomes()[5].Item2;
        var restored = CatanState.DeserializeCompact(config, 4, discard.SerializeCompact());
        Assert.That(restored.DiscardRemaining, Is.EqualTo(47));
        Assert.That(restored, Is.EqualTo(discard));
    }

    [TestCase(false, 1)]
    [TestCase(true, 0)]
    public void ProductionShortagePaysOnlyASoleClaimant(bool competingClaim, int expectedGrant)
    {
        var state = AtStage(TurnStage.PreRoll);
        var tile = Enumerable.Range(0, state.Board.Topology.TileCount)
            .First(index => state.Board.TileResource(index) != ResourceType.Desert);
        var resource = state.Board.TileResource(tile);
        var vertices = state.Board.Topology.TileVertices[tile];
        state.Board.VertexOccupancy[vertices[0]] = new VertexOccupancy(BuildingType.City, 1);
        if (competingClaim)
            state.Board.VertexOccupancy[vertices[3]] = new VertexOccupancy(BuildingType.Settlement, 2);
        var held = state.Config.ResourceCardsPerType - 1;
        state._resources[1, CatanState.ResourceToIndex(resource)] = held;

        var roll = state.Board.TileNumber(tile);
        var outcomes = new RollDiceAction(state).Outcomes();
        var outcome = (CatanState)outcomes[roll - 2].Item2;
        Assert.Multiple(() =>
        {
            Assert.That(outcomes.Select(item => item.Item1), Is.EqualTo(new[] { 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1 }));
            Assert.That(outcome.ResourceCountFor(1, resource), Is.EqualTo(held + expectedGrant));
            Assert.That(outcome.ResourceCountFor(2, resource), Is.Zero);
            Assert.That(outcome.ResourceCountInBank(resource), Is.EqualTo(1 - expectedGrant));
        });
        AssertConserved(outcome);
    }

    [Test]
    public void BankTradeOmitsEmptyResourcesAndReturnsPaymentToTheBank()
    {
        var state = AtStage(TurnStage.BuildTrade);
        var supply = state.Config.ResourceCardsPerType;
        state._resources[1, CatanState.ResourceToIndex(ResourceType.Wood)] = 4;
        state._resources[2, CatanState.ResourceToIndex(ResourceType.Ore)] = supply;

        var give = (CatanState)new TradeWithBankAction(state).DoCoreAction();
        var receive = (CatanState)new ChooseBankTradeGiveAction(give, ResourceType.Wood).DoCoreAction();
        var choices = receive.Actions().Cast<CoreAction.Deterministic>()
            .Select(action => ((ChooseBankTradeReceiveAction)action.Item).Resource);
        Assert.That(choices, Does.Not.Contain(ResourceType.Ore));
        Assert.That(() => new ChooseBankTradeReceiveAction(receive, ResourceType.Ore).DoCoreAction(),
            Throws.InvalidOperationException);
        var next = (CatanState)new ChooseBankTradeReceiveAction(receive, ResourceType.Brick).DoCoreAction();
        Assert.Multiple(() =>
        {
            Assert.That(next.ResourceCountInBank(ResourceType.Wood), Is.EqualTo(supply));
            Assert.That(next.ResourceCountInBank(ResourceType.Brick), Is.EqualTo(supply - 1));
        });
        AssertConserved(next);
    }

    [Test]
    public void YearOfPlentyFinishesAfterTakingTheLastCardInTheBank()
    {
        var state = AtStage(TurnStage.BuildTrade);
        var supply = state.Config.ResourceCardsPerType;
        for (var index = 0; index < CatanState.ResourceCount; index++)
            state._resources[2, index] = supply;
        state._resources[2, CatanState.ResourceToIndex(ResourceType.Sheep)]--;
        state._devCards[1, (int)DevCardType.YearOfPlenty] = 1;

        var choice = (CatanState)new PlayYearOfPlentyAction(state).DoCoreAction();
        var action = (ChooseYearOfPlentyResourceAction)((CoreAction.Deterministic)choice.Actions().Single()).Item;
        Assert.That(action.Resource, Is.EqualTo(ResourceType.Sheep));
        var next = (CatanState)action.DoCoreAction();
        Assert.That(next.Stage, Is.EqualTo(TurnStage.BuildTrade));
        Assert.That(next.ResourceCountInBank(ResourceType.Sheep), Is.Zero);
        AssertConserved(next);
    }

    private static CatanState AtStage(TurnStage stage)
    {
        var config = GameConfig.Mini;
        var sections = new CatanState(config, 2, new Random(7)).SerializeHumanReadable().Split('|');
        sections[3] = $"-{StateToken.EncodeTurnStage(stage)}";
        return CatanState.DeserializeHumanReadable(config, 2, string.Join('|', sections));
    }

    private static void AssertConserved(CatanState state)
    {
        for (var resource = ResourceType.Wood; resource <= ResourceType.Ore; resource++)
        {
            var held = Enumerable.Range(1, state.PlayerCount).Sum(player => state.ResourceCountFor(player, resource));
            Assert.That(held + state.ResourceCountInBank(resource), Is.EqualTo(state.Config.ResourceCardsPerType),
                $"supply of {resource}");
        }
    }
}
