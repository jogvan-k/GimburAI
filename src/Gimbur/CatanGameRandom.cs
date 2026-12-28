using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Gimbur;

/// <summary>Random streams owned by one running game, independent of its state snapshots.</summary>
public sealed class CatanGameRandom(int setupSeed)
{
    public Random Setup { get; } = new(setupSeed);
    public Random Environment { get; } = CreateStream(setupSeed, 1);
    public Random Search { get; } = CreateStream(setupSeed, 2);
    public Random Exploration { get; } = CreateStream(setupSeed, 3);

    private static Random CreateStream(int seed, int stream)
    {
        Span<byte> key = stackalloc byte[8];
        BinaryPrimitives.WriteInt32LittleEndian(key, seed);
        BinaryPrimitives.WriteInt32LittleEndian(key[4..], stream);
        var digest = SHA256.HashData(key);
        return new Random((int)(BinaryPrimitives.ReadUInt32LittleEndian(digest) % int.MaxValue));
    }
}
