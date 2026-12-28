using Gimbur.Rules;
using Kjarni;

namespace Gimbur;

public abstract class CatanAction : IComparable
{
    protected CatanAction(CatanState origin)
    {
        OriginState = origin;
    }

    public CatanState OriginState { get; }

    /// <summary>
    /// Stable numeric tag identifying the concrete action type.
    /// Used for deterministic ordering, equality, and hashing.
    /// </summary>
    public abstract byte TypeTag { get; }

    public virtual int Arg1 => 0;

    public virtual int Arg2 => 0;

    public int TargetIndex => Arg1;

    public abstract ICoreState DoCoreAction();

    /// <summary>Apply a real move using the game's environment stream for chance events.</summary>
    public virtual CatanState Sample(Random environment, out int? outcomeIndex)
    {
        outcomeIndex = null;
        return (CatanState)DoCoreAction();
    }

    public CatanState Sample(Random environment) => Sample(environment, out _);

    public int CompareTo(object? obj)
    {
        if (obj is not CatanAction other)
        {
            throw new ArgumentException("Cannot compare CatanAction with a different type", nameof(obj));
        }

        var typeCompare = TypeTag.CompareTo(other.TypeTag);
        if (typeCompare != 0)
        {
            return typeCompare;
        }

        var arg1Compare = Arg1.CompareTo(other.Arg1);
        if (arg1Compare != 0)
        {
            return arg1Compare;
        }

        return Arg2.CompareTo(other.Arg2);
    }

    public override bool Equals(object? obj)
    {
        return obj is CatanAction other
            && TypeTag == other.TypeTag
            && Arg1 == other.Arg1
            && Arg2 == other.Arg2;
    }

    public override int GetHashCode()
    {
        return HashCode.Combine(TypeTag, Arg1, Arg2);
    }
}

public abstract class CatanDeterministicAction : CatanAction, IDeterministicCoreAction
{
    protected CatanDeterministicAction(CatanState origin)
        : base(origin)
    {
    }

    public ICoreState State() => DoCoreAction();
}

public abstract class CatanStochasticAction : CatanAction, IStochasticCoreAction
{
    protected CatanStochasticAction(CatanState origin)
        : base(origin)
    {
    }

    public abstract Tuple<int, ICoreState>[] Outcomes();

    public sealed override ICoreState DoCoreAction() => Sample(Random.Shared);

    public sealed override CatanState Sample(Random environment, out int? outcomeIndex)
    {
        var outcomes = Outcomes();
        if (outcomes.Length == 0)
            throw new InvalidOperationException("Cannot sample a chance action with no outcomes.");

        var roll = outcomes.Length == 1 ? 0 : environment.Next(outcomes.Sum(outcome => outcome.Item1));
        for (var i = 0; i < outcomes.Length; i++)
        {
            roll -= outcomes[i].Item1;
            if (roll < 0)
            {
                outcomeIndex = i;
                return (CatanState)outcomes[i].Item2;
            }
        }
        throw new InvalidOperationException("Chance outcome weights must be positive.");
    }
}

public sealed class PlaceSettlementAction(CatanState origin, int vertexIndex) : CatanDeterministicAction(origin)
{
    public const byte Tag = 0;
    public int VertexIndex { get; } = vertexIndex;
    public override int Arg1 => VertexIndex;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class PlaceRoadAction(CatanState origin, int edgeIndex) : CatanDeterministicAction(origin)
{
    public const byte Tag = 1;
    public int EdgeIndex { get; } = edgeIndex;
    public override int Arg1 => EdgeIndex;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class RollDiceAction(CatanState origin) : CatanStochasticAction(origin)
{
    public const byte Tag = 2;
    public override byte TypeTag => Tag;
    public override Tuple<int, ICoreState>[] Outcomes() =>
        [.. OriginState.RollDiceOutcomes().Select(x => Tuple.Create(x.Weight, (ICoreState)x.State))];
}

public sealed class ChooseRobberTileAction(CatanState origin, int tileIndex) : CatanStochasticAction(origin)
{
    public const byte Tag = 3;
    public int TileIndex { get; } = tileIndex;
    public override int Arg1 => TileIndex;
    public override byte TypeTag => Tag;
    public override Tuple<int, ICoreState>[] Outcomes() =>
        [.. OriginState.ChooseRobberTileOutcomes(TileIndex).Select(x => Tuple.Create(x.Weight, (ICoreState)x.State))];
}

public sealed class ChooseRobberVictimAction(CatanState origin, int victimPlayer) : CatanStochasticAction(origin)
{
    public const byte Tag = 12;
    public int VictimPlayer { get; } = victimPlayer;
    public override int Arg1 => VictimPlayer;
    public override byte TypeTag => Tag;
    public override Tuple<int, ICoreState>[] Outcomes() =>
        [.. OriginState.ChooseRobberVictimOutcomes(VictimPlayer).Select(x => Tuple.Create(x.Weight, (ICoreState)x.State))];
}

public sealed class PlaceCityAction(CatanState origin, int vertexIndex) : CatanDeterministicAction(origin)
{
    public const byte Tag = 4;
    public int VertexIndex { get; } = vertexIndex;
    public override int Arg1 => VertexIndex;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class BuyRoadAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 5;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class BuySettlementAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 13;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class UpgradeCityAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 14;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class TradeWithBankAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 15;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class ChooseBankTradeGiveAction(CatanState origin, ResourceType resource) : CatanDeterministicAction(origin)
{
    public const byte Tag = 16;
    public ResourceType Resource { get; } = resource;
    public override int Arg1 => (int)Resource;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class ChooseBankTradeReceiveAction(CatanState origin, ResourceType resource) : CatanDeterministicAction(origin)
{
    public const byte Tag = 17;
    public ResourceType Resource { get; } = resource;
    public override int Arg1 => (int)Resource;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class BuyDevCardAction(CatanState origin) : CatanStochasticAction(origin)
{
    public const byte Tag = 6;
    public override byte TypeTag => Tag;
    public override Tuple<int, ICoreState>[] Outcomes() =>
        [.. OriginState.BuyDevCardOutcomes().Select(x => Tuple.Create(x.Weight, (ICoreState)x.State))];
}

public sealed class PlayKnightAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 7;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class PlayRoadBuildingAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 8;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class PlayMonopolyAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 9;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class ChooseMonopolyResourceAction(CatanState origin, ResourceType resource) : CatanDeterministicAction(origin)
{
    public const byte Tag = 10;
    public ResourceType Resource { get; } = resource;
    public override int Arg1 => (int)Resource;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class PlayYearOfPlentyAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 18;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class ChooseYearOfPlentyResourceAction(CatanState origin, ResourceType resource) : CatanDeterministicAction(origin)
{
    public const byte Tag = 19;
    public ResourceType Resource { get; } = resource;
    public override int Arg1 => (int)Resource;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class EndTurnAction(CatanState origin) : CatanDeterministicAction(origin)
{
    public const byte Tag = 11;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}

public sealed class DiscardResourceAction(CatanState origin, ResourceType resource) : CatanDeterministicAction(origin)
{
    public const byte Tag = 20;
    public ResourceType Resource { get; } = resource;
    public override int Arg1 => (int)Resource;
    public override byte TypeTag => Tag;
    public override ICoreState DoCoreAction() => OriginState.Apply(this);
}
