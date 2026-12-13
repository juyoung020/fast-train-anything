pub fn init(ctx: &Ctx, s: &Stream, state: Dev<f32>, x: &[f32]) -> Res<()> {
    ctx.upload(s, state, x)
}
pub fn sim_step(ctx: &Ctx, s: &Stream, state: Dev<f32>) -> Res<()> {
    launch_sim(ctx, s, state)
}
