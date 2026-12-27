struct FsIn
{
    float4 clip_pos : SV_Position;
    nointerpolation float4 tile_bounds_px : TEXCOORD0;
};

[shader("fragment")]
void main(FsIn input)
{
    if (input.clip_pos.x < input.tile_bounds_px.x ||
        input.clip_pos.x >= input.tile_bounds_px.z ||
        input.clip_pos.y < input.tile_bounds_px.y ||
        input.clip_pos.y >= input.tile_bounds_px.w)
    {
        discard;
    }
}
