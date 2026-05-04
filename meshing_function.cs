// MIT License

public static vec2 CubeUv(BlockSideEnum side, vec3 local)
{
    return side switch
    {
        BlockSideEnum.Top => new vec2(local.x, local.z),
        BlockSideEnum.Bottom => new vec2(local.x, 1.0f - local.z),
        BlockSideEnum.Left => new vec2(local.z, 1.0f - local.y),
        BlockSideEnum.Right => new vec2(1.0f - local.z, 1.0f - local.y),
        BlockSideEnum.Front => new vec2(local.x, 1.0f - local.y),
        BlockSideEnum.Back => new vec2(1.0f - local.x, 1.0f - local.y),
        _ => vec2.Zero
    };
}

public readonly record struct FaceDef(BlockSideEnum UvSide, vec3[] Verts, bool canBeBlocked = true);

//wx, wy, wz are world-space coordinates
//x, y, z are chunk-space coordinates
//origin and rotation not needed (just haven't cleaned up the code much)
//PrepareResult holds mesh vertices and indices
//light = sunlight
//blocklight = block light (placed blocks)
//BlockTextureHolder = texture UV coordinates
//BlockState = 66x66x66 grid of states going from -1 to +65 on each axis
public void EmitSmoothedPolygon(
            FaceDef face,
            int x,
            int y,
            int z,
            int wx, 
            int wy,
            int wz,
            vec3 origin,
            quat rotation,
            BlockState state,
            PrepareResult result,
            ref uint index,
            int light,
            int sunlight,
            BlockTextureHolder? uv,
            BlockState[,,] states)
{
    var ordered = face.Verts;

    var worldVerts = new vec3[ordered.Length];
    var worldNormals = new vec3[ordered.Length];

    var baseWorldNormal = glm.Cross(
        rotation * (ordered[1] - ordered[0]),
        rotation * (ordered[2] - ordered[0])
    ).NormalizedSafe;

    static float TriLerp(float[,,] d, float u, float v, float w)
    {
        float x00 = float.Lerp(d[0, 0, 0], d[1, 0, 0], u);
        float x10 = float.Lerp(d[0, 1, 0], d[1, 1, 0], u);
        float x01 = float.Lerp(d[0, 0, 1], d[1, 0, 1], u);
        float x11 = float.Lerp(d[0, 1, 1], d[1, 1, 1], u);

        float y0 = float.Lerp(x00, x10, v);
        float y1 = float.Lerp(x01, x11, v);

        return float.Lerp(y0, y1, w);
    }

    static vec3 TriGrad(float[,,] d, float u, float v, float w)
    {
        float du =
            (d[1, 0, 0] - d[0, 0, 0]) * (1 - v) * (1 - w) +
            (d[1, 1, 0] - d[0, 1, 0]) * v * (1 - w) +
            (d[1, 0, 1] - d[0, 0, 1]) * (1 - v) * w +
            (d[1, 1, 1] - d[0, 1, 1]) * v * w;

        float dv =
            (d[0, 1, 0] - d[0, 0, 0]) * (1 - u) * (1 - w) +
            (d[1, 1, 0] - d[1, 0, 0]) * u * (1 - w) +
            (d[0, 1, 1] - d[0, 0, 1]) * (1 - u) * w +
            (d[1, 1, 1] - d[1, 0, 1]) * u * w;

        float dw =
            (d[0, 0, 1] - d[0, 0, 0]) * (1 - u) * (1 - v) +
            (d[1, 0, 1] - d[1, 0, 0]) * u * (1 - v) +
            (d[0, 1, 1] - d[0, 1, 0]) * (1 - u) * v +
            (d[1, 1, 1] - d[1, 1, 0]) * u * v;

        return new vec3(du, dv, dw);
    }
    for (int i = 0; i < ordered.Length; i++)
    {
        vec3 start = rotation * (ordered[i] - 0.5f) + origin;
        ivec3 ip = (ivec3)vec3.Floor(start - new vec3(x, y, z) + new vec3(wx, wy, wz));
        var seed = GetSeedFromXYZ(ip.x, ip.y, ip.z);
        float s_offs = GetRand(ref seed) * 0.2f;

        float[,,] d = new float[2, 2, 2];
        bool nearSharpNeighbor = false;

        for (int sx = 0; sx <= 1; sx++)
        {
            for (int sy = 0; sy <= 1; sy++)
            {
                for (int sz = 0; sz <= 1; sz++)
                {
                    vec3 offset = new vec3(
                        sx == 0 ? -0.5f : 0.5f,
                        sy == 0 ? -0.5f : 0.5f,
                        sz == 0 ? -0.5f : 0.5f
                    );

                    vec3 samplePos = start + offset;
                    ivec3 p = (ivec3)glm.Floor(samplePos);

                    var st = states[p.x + 1, p.y + 1, p.z + 1];
                    if (st.Parent is ShapedBlock)
                    {
                        d[sx, sy, sz] = -1.0f;
                        if (st.GetValue(ShapedBlock.Shape) != (int)ShapedBlockProperty.Smooth)
                        {
                            nearSharpNeighbor = true;
                        } else
                        {
                            
                        }
                    }
                    else
                    {
                        d[sx, sy, sz] = 1.0f;
                    }
                }
            }
        }

        if (!nearSharpNeighbor)
        {
            start.y += s_offs;
        }
        vec3 current = start;
        vec3 normal = baseWorldNormal;

        vec3 local = current - start + new vec3(0.5f);

        float u = float.Clamp(local.x, 0.0f, 1.0f);
        float v = float.Clamp(local.y, 0.0f, 1.0f);
        float w = float.Clamp(local.z, 0.0f, 1.0f);

        float f = TriLerp(d, u, v, w);
        vec3 grad = TriGrad(d, u, v, w);

        float gradLenSq = glm.Dot(grad, grad);
        if (gradLenSq > 0.00001f)
        {
            normal = grad.NormalizedSafe;
            if (glm.Dot(normal, baseWorldNormal) < 0.0f)
            {
                normal = -normal;
            }

            vec3 move = -f / gradLenSq * grad;

            float maxStep = nearSharpNeighbor ? 0.0f : 0.6f;
            float moveLenSq = glm.Dot(move, move);
            if (moveLenSq > maxStep * maxStep)
            {
                move = move.NormalizedSafe * maxStep;
            }

            current += move * 1.25f;
        }

        worldVerts[i] = current;
        worldNormals[i] = normal;
    }

    var UvSide = BlockSideEnum.Top;
    for (int i = 1; i < ordered.Length - 1; i++)
    {
        var dot = vec3.Dot(worldNormals[i], vec3.UnitY);
        AddVertex(dot > 0.5f ? UvSide : face.UvSide, x, y, z, worldVerts[0], CubeUv(face.UvSide, ordered[0]), worldNormals[0], result, state, light, sunlight, uv);
        AddVertex(dot > 0.5f ? UvSide : face.UvSide, x, y, z, worldVerts[i], CubeUv(face.UvSide, ordered[i]), worldNormals[i], result, state, light, sunlight, uv);
        AddVertex(dot > 0.5f ? UvSide : face.UvSide, x, y, z, worldVerts[i + 1], CubeUv(face.UvSide, ordered[i + 1]), worldNormals[i + 1], result, state, light, sunlight, uv);

        result.indices.Add(index + 0);
        result.indices.Add(index + 1);
        result.indices.Add(index + 2);
        index += 3;
    }
}