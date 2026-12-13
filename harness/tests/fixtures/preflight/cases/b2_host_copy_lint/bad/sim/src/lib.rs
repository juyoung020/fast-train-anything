pub fn sim_step(ctx: &Ctx, s: &Stream, state: Dev<f32>) -> Res<Vec<f32>> {
    launch_sim(ctx, s, state)?;
    let obs = ctx.download(s, state)?;
    Ok(obs)
}
