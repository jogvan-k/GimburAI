using Gimbur.Rules;
using Gimbur.Cli;
using Kjarni;

namespace Gimbur.Rules.Tests;

public class CatanStateTests
{
    /// <summary>
    /// Unwraps CoreAction[] from Actions() into CatanAction instances.
    /// </summary>
    private static IEnumerable<Gimbur.CatanAction> GetCatanActions(Gimbur.CatanState state) =>
        state.Actions().Select(ca => ca.IsDeterministic
            ? (Gimbur.CatanAction)(Gimbur.CatanDeterministicAction)((CoreAction.Deterministic)ca).Item
            : (Gimbur.CatanAction)(Gimbur.CatanStochasticAction)((CoreAction.Stochastic)ca).Item);

    [Test]
    public void StandardInitialPlacement_UsesSnakeOrder()
    {
        var state = new Gimbur.CatanState(GameConfig.Standard, 3, new Random(123));
        var playersAtSettlementTurns = new List<int>();

        while (state.Stage is not TurnStage.PreRoll)
        {
            if (state.Stage is TurnStage.PlaceFirstSettlement or TurnStage.PlaceSecondSettlement)
            {
                playersAtSettlementTurns.Add(state.CurrentPlayer);
            }

            var action = GetCatanActions(state).First();
            state = (Gimbur.CatanState)action.DoCoreAction();
        }

        Assert.That(playersAtSettlementTurns, Is.EqualTo(new[] { 1, 2, 3, 3, 2, 1 }));
    }

    [Test]
    public void RoadActions_AreAdjacentToPendingSettlement()
    {
        var state = new Gimbur.CatanState(GameConfig.Standard, 3, new Random(123));
        var settlement = GetCatanActions(state).First();
        state = (Gimbur.CatanState)settlement.DoCoreAction();

        Assert.That(state.Stage, Is.EqualTo(TurnStage.PlaceFirstRoad));
        Assert.That(state.PendingSettlementVertex, Is.Not.Null);

        var pending = state.PendingSettlementVertex!.Value;
        var expected = state.Board.Topology.VertexEdges[pending].ToHashSet();
        var actual = GetCatanActions(state).Select(a => a.TargetIndex).ToHashSet();

        Assert.That(actual, Is.SubsetOf(expected));
        Assert.That(actual.Count, Is.GreaterThan(0));
    }

    [Test]
    public void MiniInitialPlacement_CompletesToPreRollTurnOne()
    {
        var state = new Gimbur.CatanState(GameConfig.Mini, 2, new Random(55));

        while (state.Stage is not TurnStage.PreRoll)
        {
            var action = GetCatanActions(state).First();
            state = (Gimbur.CatanState)action.DoCoreAction();
        }

        Assert.That(state.TurnNumber, Is.EqualTo(1));
        Assert.That(state.CurrentPlayer, Is.EqualTo(1));
        Assert.That(state.Board.SettlementCount(1), Is.EqualTo(1));
        Assert.That(state.Board.SettlementCount(2), Is.EqualTo(1));
        Assert.That(state.Board.RoadCount(1), Is.EqualTo(1));
        Assert.That(state.Board.RoadCount(2), Is.EqualTo(1));
    }

    [Test]
    public void MiniFirstSettlement_GrantsAdjacentNonDesertResources()
    {
        var state = new Gimbur.CatanState(GameConfig.Mini, 2, new Random(55));
        var player = state.CurrentPlayer;
        var settlementAction = GetCatanActions(state).First();
        var targetVertex = settlementAction.TargetIndex;
        var expected = Enum.GetValues<ResourceType>()
            .Where(resource => resource != ResourceType.Desert)
            .ToDictionary(resource => resource, _ => 0);

        foreach (var tileIndex in state.Board.Topology.VertexTiles[targetVertex])
        {
            var resource = state.Board.TileResource(tileIndex);
            if (resource != ResourceType.Desert)
                expected[resource]++;
        }

        var next = (Gimbur.CatanState)settlementAction.DoCoreAction();

        Assert.Multiple(() =>
        {
            Assert.That(next.Stage, Is.EqualTo(TurnStage.PlaceFirstRoad));
            foreach (var (resource, count) in expected)
                Assert.That(next.ResourceCountFor(player, resource), Is.EqualTo(count));
        });
    }

    [Test]
    public void FinalPlacementRoad_ResultMatchesPlacementLeafBoundary()
    {
        var state = new Gimbur.CatanState(GameConfig.Mini, 2, new Random(55));

        while (!(state.Stage == TurnStage.PlaceFirstRoad && state.CurrentPlayer == 2))
        {
            state = (Gimbur.CatanState)GetCatanActions(state).First().DoCoreAction();
        }

        Assert.That(SimulationRunner.IsPlacementLeafBoundary(state), Is.False);

        var result = (Gimbur.CatanState)GetCatanActions(state).First().DoCoreAction();

        Assert.Multiple(() =>
        {
            Assert.That(result.TurnNumber, Is.EqualTo(1));
            Assert.That(result.Stage, Is.EqualTo(TurnStage.PreRoll));
            Assert.That(SimulationRunner.IsPlacementLeafBoundary(result), Is.True);
            Assert.That(GetCatanActions(result).Single(), Is.TypeOf<Gimbur.RollDiceAction>());
        });
    }

    [Test]
    public void Serialization_RoundTrips()
    {
        var state = new Gimbur.CatanState(GameConfig.Standard, 3, new Random(777));

        for (var i = 0; i < 4; i++)
        {
            var action = GetCatanActions(state).First();
            state = (Gimbur.CatanState)action.DoCoreAction();
        }

        var serialized = state.SerializeHumanReadable();
        var parsed = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Standard, 3, serialized);

        Assert.That(parsed.SerializeHumanReadable(), Is.EqualTo(serialized));
        Assert.That(parsed.GetHashCode(), Is.EqualTo(state.GetHashCode()));
    }

    [Test]
    public void Serialization_RestoresExactDevelopmentDeckAndWinner()
    {
        var state = new Gimbur.CatanState(GameConfig.Mini, 2, new Random(777));
        var serialized = state.SerializeHumanReadable();
        var sections = serialized.Split('|');
        sections[12] = "32100";
        sections[13] = "+";

        var parsed = Gimbur.CatanState.DeserializeHumanReadable(
            GameConfig.Mini, 2, string.Join('|', sections));

        Assert.Multiple(() =>
        {
            Assert.That(parsed.DevCardsRemaining(DevCardType.Knight), Is.EqualTo(3));
            Assert.That(parsed.DevCardsRemaining(DevCardType.VictoryPoint), Is.EqualTo(2));
            Assert.That(parsed.DevCardsRemaining(DevCardType.RoadBuilding), Is.EqualTo(1));
            Assert.That(parsed.DevCardsRemaining(DevCardType.Monopoly), Is.Zero);
            Assert.That(parsed.DevCardsRemaining(DevCardType.YearOfPlenty), Is.Zero);
            Assert.That(parsed.WinnerPlayer, Is.EqualTo(2));
            Assert.That(parsed.CurrentPlayer, Is.EqualTo(1));
            Assert.That(parsed.TerminalUtilities(), Is.EqualTo(new[] { 0.0, 1.0 }));
        });
    }

    [Test]
    public void RestoredTerminalUtilityUsesWinnerRatherThanActorOrTurnOwner()
    {
        var config = GameConfig.Standard;
        var state = new CatanState(config, 3, new Random(17));
        var sections = state.SerializeHumanReadable().Split('|');
        sections[3] = "+d";
        sections[7] = "00000/20000/00000";
        sections[11] = "1-0_0";
        sections[13] = "*";

        var restored = CatanState.DeserializeHumanReadable(config, 3, string.Join('|', sections));
        Assert.Multiple(() =>
        {
            Assert.That(restored.CurrentPlayer, Is.EqualTo(2));
            Assert.That(restored.TurnOwner, Is.EqualTo(1));
            Assert.That(restored.WinnerPlayer, Is.EqualTo(3));
            Assert.That(restored.TerminalUtilities(), Is.EqualTo(new[] { 0.0, 0.0, 1.0 }));
            Assert.That(restored.Actions(), Is.Empty);
        });
    }

    [Test]
    public void WhenMultipleSeatsQualifyOnlyTheTurnOwnerWins()
    {
        var config = GameConfig.Standard;
        var state = new CatanState(config, 3, new Random(17));
        for (var player = 1; player <= 2; player++)
        {
            for (var city = 0; city < 3; city++)
            {
                var vertex = Enumerable.Range(0, state.Board.Topology.VertexCount)
                    .First(index => state.Board.CanPlaceSettlement(index, player));
                state.Board.VertexOccupancy[vertex] = new VertexOccupancy(BuildingType.City, player);
            }
            state._devCards[player, (int)DevCardType.VictoryPoint] = 2;
        }
        var sections = state.SerializeHumanReadable().Split('|');
        sections[3] = "+t";
        sections[4] = "-+";
        var ready = CatanState.DeserializeHumanReadable(config, 3, string.Join('|', sections));

        Assert.That(ready.VictoryPointsFor(1), Is.EqualTo(10));
        Assert.That(ready.VictoryPointsFor(2), Is.EqualTo(10));
        ready.RefreshVictory();
        Assert.That(ready.WinnerPlayer, Is.EqualTo(2));
        Assert.That(ready.TerminalUtilities(), Is.EqualTo(new[] { 0.0, 1.0, 0.0 }));
    }

    [Test]
    public void SecondSettlement_GrantsAdjacentNonDesertResources()
    {
        var state = new Gimbur.CatanState(GameConfig.Standard, 3, new Random(123));

        while (!(state.Stage == TurnStage.PlaceSecondSettlement && state.CurrentPlayer == 3))
        {
            var step = GetCatanActions(state).First();
            state = (Gimbur.CatanState)step.DoCoreAction();
        }

        var player = state.CurrentPlayer;
        var settlementAction = GetCatanActions(state).First();
        var targetVertex = settlementAction.TargetIndex;

        var expected = new Dictionary<ResourceType, int>
        {
            [ResourceType.Wood] = 0,
            [ResourceType.Brick] = 0,
            [ResourceType.Sheep] = 0,
            [ResourceType.Wheat] = 0,
            [ResourceType.Ore] = 0,
        };

        foreach (var tileIndex in state.Board.Topology.VertexTiles[targetVertex])
        {
            var resource = state.Board.TileResource(tileIndex);
            if (resource != ResourceType.Desert)
            {
                expected[resource]++;
            }
        }

        var next = (Gimbur.CatanState)settlementAction.DoCoreAction();
        Assert.That(next.Stage, Is.EqualTo(TurnStage.PlaceSecondRoad));

        Assert.That(next.ResourceCountFor(player, ResourceType.Wood), Is.EqualTo(expected[ResourceType.Wood]));
        Assert.That(next.ResourceCountFor(player, ResourceType.Brick), Is.EqualTo(expected[ResourceType.Brick]));
        Assert.That(next.ResourceCountFor(player, ResourceType.Sheep), Is.EqualTo(expected[ResourceType.Sheep]));
        Assert.That(next.ResourceCountFor(player, ResourceType.Wheat), Is.EqualTo(expected[ResourceType.Wheat]));
        Assert.That(next.ResourceCountFor(player, ResourceType.Ore), Is.EqualTo(expected[ResourceType.Ore]));
    }

    [Test]
    public void RollDice_ProducesResources_AndSevenTriggersRobberStage()
    {
        var state = ReachPreRoll(new Gimbur.CatanState(GameConfig.Standard, 3, new Random(42)));
        var rollAction = GetCatanActions(state)
            .Single(a => a is Gimbur.RollDiceAction);
        var next = (Gimbur.CatanState)rollAction.DoCoreAction();

        Assert.That(next.Stage is TurnStage.ChooseRobberLocation or TurnStage.BuildTrade, Is.True);
    }

    [Test]
    public void SevenRoll_SkipsThresholdAndResumesTheTurnOwnerAfterPrivateDiscards()
    {
        var state = ReachPreRoll(new Gimbur.CatanState(GameConfig.Standard, 3, new Random(42)));
        var serialized = state.SerializeHumanReadable();
        for (var player = 1; player <= 3; player++)
        {
            serialized = SetResource(serialized, state, player, ResourceType.Wood, player == 1 ? 7 : 0);
            serialized = SetResource(serialized, state, player, ResourceType.Brick, player == 2 ? 5 : 0);
            serialized = SetResource(serialized, state, player, ResourceType.Sheep, 0);
            serialized = SetResource(serialized, state, player, ResourceType.Wheat, player == 2 ? 4 : 0);
            serialized = SetResource(serialized, state, player, ResourceType.Ore, player == 3 ? 8 : 0);
        }

        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Standard, 3, serialized);
        var next = (CatanState)new RollDiceAction(loaded).Outcomes()[5].Item2;
        Assert.That(next.Stage, Is.EqualTo(TurnStage.ChooseDiscard));
        Assert.That(next.CurrentPlayer, Is.EqualTo(2));
        Assert.That(next.TurnOwner, Is.EqualTo(1));
        Assert.That(next.DiscardRemaining, Is.EqualTo(4));
        Assert.That(GetCatanActions(next).OfType<DiscardResourceAction>().Select(action => action.Resource),
            Is.EquivalentTo(new[] { ResourceType.Wheat, ResourceType.Brick }));
        Assert.That(() => new DiscardResourceAction(next, ResourceType.Ore).DoCoreAction(),
            Throws.InvalidOperationException);

        next = (CatanState)new DiscardResourceAction(next, ResourceType.Brick).DoCoreAction();
        var restored = CatanState.DeserializeCompact(GameConfig.Standard, 3, next.SerializeCompact());
        Assert.That(restored, Is.EqualTo(next));
        for (var index = 0; index < 3; index++)
            restored = (CatanState)new DiscardResourceAction(restored, ResourceType.Wheat).DoCoreAction();
        Assert.That(restored.CurrentPlayer, Is.EqualTo(3));
        Assert.That(restored.DiscardRemaining, Is.EqualTo(4));
        for (var index = 0; index < 4; index++)
            restored = (CatanState)new DiscardResourceAction(restored, ResourceType.Ore).DoCoreAction();

        Assert.Multiple(() =>
        {
            Assert.That(restored.CurrentPlayer, Is.EqualTo(1));
            Assert.That(restored.Stage, Is.EqualTo(TurnStage.ChooseRobberLocation));
            Assert.That(restored.TotalResourceCards(1), Is.EqualTo(7));
            Assert.That(restored.TotalResourceCards(2), Is.EqualTo(5));
            Assert.That(restored.TotalResourceCards(3), Is.EqualTo(4));
            Assert.That(restored.ResourceCountInBank(ResourceType.Ore), Is.EqualTo(15));
        });
    }

    [Test]
    public void RobberPlacement_StealsOneCardFromAdjacentOpponent()
    {
        var baseState = ReachPreRoll(new Gimbur.CatanState(GameConfig.Standard, 3, new Random(42)));
        var (_, robberState) = ReachAfterSevenRoll(baseState);

        var current = robberState.CurrentPlayer;
        var targetTile = FindRobberTargetWithVictim(robberState, out var victim);
        Assert.That(victim, Is.GreaterThan(0));

        var serialized = robberState.SerializeHumanReadable();
        serialized = SetResource(serialized, robberState, current, ResourceType.Brick, 0);
        serialized = SetResource(serialized, robberState, victim, ResourceType.Brick, 3);
        serialized = SetResource(serialized, robberState, victim, ResourceType.Wood, 0);
        serialized = SetResource(serialized, robberState, victim, ResourceType.Sheep, 0);
        serialized = SetResource(serialized, robberState, victim, ResourceType.Wheat, 0);
        serialized = SetResource(serialized, robberState, victim, ResourceType.Ore, 0);
        for (var player = 1; player <= robberState.PlayerCount; player++)
        {
            if (player == current || player == victim)
            {
                continue;
            }

            serialized = SetResource(serialized, robberState, player, ResourceType.Brick, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Wood, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Sheep, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Wheat, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Ore, 0);
        }

        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Standard, 3, serialized);
        var beforeCurrent = loaded.ResourceCountFor(current, ResourceType.Brick);
        var beforeVictim = loaded.ResourceCountFor(victim, ResourceType.Brick);
        var place = new Gimbur.ChooseRobberTileAction(loaded, targetTile);
        var next = (Gimbur.CatanState)place.DoCoreAction();

        Assert.That(next.Stage, Is.EqualTo(TurnStage.BuildTrade));
        Assert.That(next.ResourceCountFor(current, ResourceType.Brick), Is.EqualTo(beforeCurrent + 1));
        Assert.That(next.ResourceCountFor(victim, ResourceType.Brick), Is.EqualTo(beforeVictim - 1));
    }

    [Test]
    public void BuildTrade_GeneratesTradeBuildAndDevActions()
    {
        var buildTrade = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Standard, 3, new Random(42)));

        var current = buildTrade.CurrentPlayer;
        var serialized = buildTrade.SerializeHumanReadable();
        foreach (var resource in new[] { ResourceType.Wood, ResourceType.Brick, ResourceType.Sheep, ResourceType.Wheat, ResourceType.Ore })
        {
            serialized = SetResource(serialized, buildTrade, current, resource, 6);
        }

        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.Monopoly, 1);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.YearOfPlenty, 1);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.RoadBuilding, 1);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.Knight, 1);
        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Standard, 3, serialized);

        var actions = GetCatanActions(loaded).ToArray();
        Assert.That(actions.Any(a => a is Gimbur.EndTurnAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.TradeWithBankAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.BuyRoadAction), Is.True);
        Assert.That(
            actions.Any(a => a is Gimbur.BuySettlementAction or Gimbur.UpgradeCityAction),
            Is.True);
        Assert.That(actions.Any(a => a is Gimbur.BuyDevCardAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.PlayMonopolyAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.PlayYearOfPlentyAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.PlayRoadBuildingAction), Is.True);
        Assert.That(actions.Any(a => a is Gimbur.PlayKnightAction), Is.True);
    }

    [Test]
    public void DevCardBoughtThisTurn_CannotBePlayedUntilNextTurn()
    {
        var buildTrade = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Mini, 2, new Random(42)));

        var current = buildTrade.CurrentPlayer;
        var serialized = buildTrade.SerializeHumanReadable();
        foreach (var resource in new[] { ResourceType.Wood, ResourceType.Brick, ResourceType.Sheep, ResourceType.Wheat, ResourceType.Ore })
        {
            serialized = SetResource(serialized, buildTrade, current, resource, 6);
        }

        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.VictoryPoint, GameConfig.Mini.DevCardCounts[DevCardType.VictoryPoint]);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.RoadBuilding, GameConfig.Mini.DevCardCounts[DevCardType.RoadBuilding]);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.Monopoly, GameConfig.Mini.DevCardCounts[DevCardType.Monopoly]);
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.YearOfPlenty, GameConfig.Mini.DevCardCounts[DevCardType.YearOfPlenty]);
        var sections = serialized.Split('|');
        sections[12] = "70000"; // Only knights remain available to buy.
        serialized = string.Join('|', sections);

        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serialized);
        var buyKnight = GetCatanActions(loaded).Single(a => a is Gimbur.BuyDevCardAction);
        var afterBuy = (Gimbur.CatanState)buyKnight.DoCoreAction();

        Assert.That(GetCatanActions(afterBuy).Any(a => a is Gimbur.PlayKnightAction), Is.False);

        var endTurnP1 = GetCatanActions(afterBuy).First(a => a is Gimbur.EndTurnAction);
        var p2PreRoll = (Gimbur.CatanState)endTurnP1.DoCoreAction();
        var p2Roll = GetCatanActions(p2PreRoll).Single(a => a is Gimbur.RollDiceAction);
        var p2BuildTrade = ResolveRobberStages((Gimbur.CatanState)p2Roll.DoCoreAction());
        var endTurnP2 = GetCatanActions(p2BuildTrade).First(a => a is Gimbur.EndTurnAction);
        var p1PreRollAgain = (Gimbur.CatanState)endTurnP2.DoCoreAction();
        var p1RollAgain = GetCatanActions(p1PreRollAgain).Single(a => a is Gimbur.RollDiceAction);
        var p1BuildTradeAgain = ResolveRobberStages((Gimbur.CatanState)p1RollAgain.DoCoreAction());

        Assert.That(GetCatanActions(p1BuildTradeAgain).Any(a => a is Gimbur.PlayKnightAction), Is.True);
    }

    [Test]
    public void PlayKnight_IsSingleAction_AndTransitionsToRobberPlacementStage()
    {
        var buildTrade = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Mini, 2, new Random(13)));

        var current = buildTrade.CurrentPlayer;
        var serialized = buildTrade.SerializeHumanReadable();
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.Knight, 1);
        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serialized);

        var knightActions = GetCatanActions(loaded)
            .Where(a => a is Gimbur.PlayKnightAction)
            .ToArray();
        Assert.That(knightActions.Length, Is.EqualTo(1));
        Assert.That(knightActions[0].Arg1, Is.EqualTo(0));

        var afterKnight = (Gimbur.CatanState)knightActions[0].DoCoreAction();
        Assert.That(afterKnight.Stage, Is.EqualTo(TurnStage.ChooseRobberLocation));
        Assert.That(GetCatanActions(afterKnight).All(a => a is Gimbur.ChooseRobberTileAction), Is.True);
    }

    [Test]
    public void PlayRoadBuilding_StartsTwoConsecutiveFreeRoadPlacements()
    {
        Gimbur.CatanState? buildTrade = null;
        for (var seed = 1; seed <= 100; seed++)
        {
            var buildTradeCandidate = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Mini, 2, new Random(seed)));

            var currentCandidate = buildTradeCandidate.CurrentPlayer;
            var serializedCandidate = buildTradeCandidate.SerializeHumanReadable();
            serializedCandidate = SetDevCard(serializedCandidate, buildTradeCandidate, currentCandidate, DevCardType.RoadBuilding, 1);
            var loadedCandidate = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serializedCandidate);

            if (GetCatanActions(loadedCandidate).Any(a => a is Gimbur.PlayRoadBuildingAction))
            {
                buildTrade = buildTradeCandidate;
                break;
            }
        }

        Assert.That(buildTrade, Is.Not.Null);

        var current = buildTrade!.CurrentPlayer;
        var serialized = buildTrade.SerializeHumanReadable();
        serialized = SetDevCard(serialized, buildTrade, current, DevCardType.RoadBuilding, 1);
        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serialized);

        var playRoadBuilding = GetCatanActions(loaded)
            .Single(a => a is Gimbur.PlayRoadBuildingAction);
        var pending2 = (Gimbur.CatanState)playRoadBuilding.DoCoreAction();
        Assert.That(pending2.PendingRoadBuildingPlacementsFor(current), Is.EqualTo(2));
        Assert.That(pending2.Stage, Is.EqualTo(TurnStage.PlaceRoadBuildingFirst));
        Assert.That(
            GetCatanActions(pending2).All(a => a is Gimbur.PlaceRoadAction),
            Is.True);

        var firstRoad = GetCatanActions(pending2).First();
        var pending1 = (Gimbur.CatanState)firstRoad.DoCoreAction();
        Assert.That(pending1.PendingRoadBuildingPlacementsFor(current), Is.EqualTo(1));
        Assert.That(pending1.Stage, Is.EqualTo(TurnStage.PlaceRoadCommitted));
        Assert.That(
            GetCatanActions(pending1).All(a => a is Gimbur.PlaceRoadAction),
            Is.True);

        var secondRoad = GetCatanActions(pending1).First();
        var backToBuildTrade = (Gimbur.CatanState)secondRoad.DoCoreAction();
        Assert.That(backToBuildTrade.PendingRoadBuildingPlacementsFor(current), Is.EqualTo(0));
        Assert.That(GetCatanActions(backToBuildTrade).Any(a => a is Gimbur.EndTurnAction), Is.True);
    }

    [Test]
    public void StagedPendingState_RoundTripsAndAllowsOnlyMandatoryCompletion()
    {
        var state = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Mini, 2, new Random(42)));
        var player = state.CurrentPlayer;
        var serialized = SetResource(state.SerializeHumanReadable(), state, player, ResourceType.Wood, 8);
        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serialized);

        var giveStage = (Gimbur.CatanState)GetCatanActions(loaded).OfType<Gimbur.TradeWithBankAction>().Single().DoCoreAction();
        var receiveStage = (Gimbur.CatanState)GetCatanActions(giveStage).OfType<Gimbur.ChooseBankTradeGiveAction>()
            .Single(a => a.Resource == ResourceType.Wood).DoCoreAction();
        var roundTripped = Gimbur.CatanState.DeserializeCompact(
            GameConfig.Mini, 2, receiveStage.SerializeCompact());

        Assert.Multiple(() =>
        {
            Assert.That(roundTripped.Stage, Is.EqualTo(TurnStage.ChooseBankTradeReceive));
            Assert.That(GetCatanActions(roundTripped), Is.All.TypeOf<Gimbur.ChooseBankTradeReceiveAction>());
            Assert.That(roundTripped.SerializeHumanReadable(), Is.EqualTo(receiveStage.SerializeHumanReadable()));
        });
    }

    [Test]
    public void PlayingDevelopmentCard_HidesOtherDevelopmentCardInitiationsForTurn()
    {
        var state = ReachBuildTrade(new Gimbur.CatanState(GameConfig.Mini, 2, new Random(42)));
        var player = state.CurrentPlayer;
        var serialized = SetDevCard(state.SerializeHumanReadable(), state, player, DevCardType.Monopoly, 1);
        serialized = SetDevCard(serialized, state, player, DevCardType.YearOfPlenty, 1);
        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Mini, 2, serialized);

        var choice = (Gimbur.CatanState)GetCatanActions(loaded).OfType<Gimbur.PlayMonopolyAction>().Single().DoCoreAction();
        var completed = (Gimbur.CatanState)GetCatanActions(choice).OfType<Gimbur.ChooseMonopolyResourceAction>().First().DoCoreAction();

        Assert.That(GetCatanActions(completed).Any(a => a is Gimbur.PlayYearOfPlentyAction), Is.False);
    }

    [Test]
    public void RobberPlacement_WithMultipleVictims_TransitionsToChooseVictimStage()
    {
        var state = ReachPreRoll(new Gimbur.CatanState(GameConfig.Standard, 3, new Random(123)));
        var (_, robberState) = ReachAfterSevenRoll(state);
        var targetTile = FindRobberTargetWithMultipleVictims(robberState);
        Assert.That(targetTile, Is.GreaterThanOrEqualTo(0));

        var serialized = robberState.SerializeHumanReadable();
        for (var player = 1; player <= robberState.PlayerCount; player++)
        {
            if (player == robberState.CurrentPlayer)
            {
                continue;
            }

            serialized = SetResource(serialized, robberState, player, ResourceType.Brick, 1);
            serialized = SetResource(serialized, robberState, player, ResourceType.Wood, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Sheep, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Wheat, 0);
            serialized = SetResource(serialized, robberState, player, ResourceType.Ore, 0);
        }

        var loaded = Gimbur.CatanState.DeserializeHumanReadable(GameConfig.Standard, 3, serialized);
        var place = new Gimbur.ChooseRobberTileAction(loaded, targetTile);
        var next = (Gimbur.CatanState)place.DoCoreAction();

        Assert.That(next.Stage, Is.EqualTo(TurnStage.ChooseRobberVictim));
        var victimActions = GetCatanActions(next)
            .Where(a => a is Gimbur.ChooseRobberVictimAction)
            .ToArray();
        Assert.That(victimActions.Length, Is.GreaterThanOrEqualTo(2));
    }

    private static Gimbur.CatanState ReachBuildTrade(Gimbur.CatanState state)
    {
        var working = ReachPreRoll(state);
        for (var i = 0; i < 200; i++)
        {
            var roll = GetCatanActions(working).Single(a => a is Gimbur.RollDiceAction);
            working = (Gimbur.CatanState)roll.DoCoreAction();
            if (working.Stage == TurnStage.BuildTrade)
            {
                return working;
            }

            if (working.Stage is TurnStage.ChooseDiscard or TurnStage.ChooseRobberLocation or TurnStage.ChooseRobberVictim)
            {
                working = ResolveRobberStages(working);
                return working;
            }
        }

        Assert.Fail("Could not reach build/trade stage.");
        return working;
    }

    private static (Gimbur.CatanState BeforeSeven, Gimbur.CatanState AfterSeven) ReachAfterSevenRoll(Gimbur.CatanState state)
    {
        var working = ReachPreRoll(state);
        for (var i = 0; i < 300; i++)
        {
            var beforeRoll = working;
            var roll = GetCatanActions(working).Single(a => a is Gimbur.RollDiceAction);
            working = (Gimbur.CatanState)roll.DoCoreAction();
            while (working.Stage == TurnStage.ChooseDiscard)
                working = (CatanState)GetCatanActions(working).First().DoCoreAction();
            if (working.Stage == TurnStage.ChooseRobberLocation)
            {
                return (beforeRoll, working);
            }

            if (working.Stage == TurnStage.BuildTrade)
            {
                var endTurn = GetCatanActions(working).First(a => a is Gimbur.EndTurnAction);
                working = (Gimbur.CatanState)endTurn.DoCoreAction();
            }
        }

        Assert.Fail("Could not reach a seven-roll robber stage.");
        return (working, working);
    }

    private static Gimbur.CatanState ResolveRobberStages(Gimbur.CatanState state)
    {
        var working = state;
        while (working.Stage is TurnStage.ChooseDiscard or TurnStage.ChooseRobberLocation or TurnStage.ChooseRobberVictim)
        {
            var action = GetCatanActions(working).First();
            working = (Gimbur.CatanState)action.DoCoreAction();
        }

        return working;
    }

    private static Gimbur.CatanState ReachPreRoll(Gimbur.CatanState state)
    {
        while (state.Stage != TurnStage.PreRoll)
        {
            var action = GetCatanActions(state).First();
            state = (Gimbur.CatanState)action.DoCoreAction();
        }

        return state;
    }

    private static int TotalResources(Gimbur.CatanState state)
    {
        var total = 0;
        for (var player = 1; player <= state.PlayerCount; player++)
        {
            total += state.TotalResourceCards(player);
        }

        return total;
    }

    private static int FindRobberTargetWithVictim(Gimbur.CatanState state, out int victim)
    {
        for (var tile = 0; tile < state.Board.Topology.TileCount; tile++)
        {
            if (tile == state.Board.RobberTile)
            {
                continue;
            }

            var candidates = state.Board.Topology.TileVertices[tile]
                .Select(v => state.Board.VertexOccupancy[v].Player)
                .Where(p => p != 0 && p != state.CurrentPlayer && state.TotalResourceCards(p) > 0)
                .Distinct()
                .OrderBy(p => p)
                .ToArray();

            if (candidates.Length > 0)
            {
                victim = candidates[0];
                return tile;
            }
        }

        victim = 0;
        return 0;
    }

    private static int FindRobberTargetWithMultipleVictims(Gimbur.CatanState state)
    {
        for (var tile = 0; tile < state.Board.Topology.TileCount; tile++)
        {
            if (tile == state.Board.RobberTile)
            {
                continue;
            }

            var victims = state.Board.Topology.TileVertices[tile]
                .Select(v => state.Board.VertexOccupancy[v].Player)
                .Where(p => p != 0 && p != state.CurrentPlayer)
                .Distinct()
                .OrderBy(p => p)
                .ToArray();

            if (victims.Length >= 2)
            {
                return tile;
            }
        }

        return -1;
    }

    private static string SetResource(
        string serialized,
        Gimbur.CatanState state,
        int player,
        ResourceType resource,
        int value)
    {
        // Section 7 (index 7): per-player resources, 5 chars per player, '/' between players
        var sections = serialized.Split('|');
        var groups = sections[7].Split('/');
        var chars = groups[player - 1].ToCharArray();
        chars[ResourceIndex(resource)] = CrockfordBase32.Encode(value);
        groups[player - 1] = new string(chars);
        sections[7] = string.Join('/', groups);
        return string.Join('|', sections);
    }

    private static string SetDevCard(
        string serialized,
        Gimbur.CatanState state,
        int player,
        DevCardType card,
        int value)
    {
        // Section 9 (index 9): per-player dev cards, 5 chars per player, '/' between players
        var sections = serialized.Split('|');
        var groups = sections[9].Split('/');
        var chars = groups[player - 1].ToCharArray();
        chars[(int)card] = CrockfordBase32.Encode(value);
        groups[player - 1] = new string(chars);
        sections[9] = string.Join('/', groups);
        return string.Join('|', sections);
    }

    private static int ResourceIndex(ResourceType resource) => resource switch
    {
        ResourceType.Wood => 0,
        ResourceType.Brick => 1,
        ResourceType.Sheep => 2,
        ResourceType.Wheat => 3,
        ResourceType.Ore => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(resource), resource, null),
    };
}
