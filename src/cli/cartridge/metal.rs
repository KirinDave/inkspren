use super::{BenchArgs, CartridgeSettings, HarnessArgs, PackArgs, ReadArgs};
use inkspren_core::{effort_str, tokenizer::Tokenizer, Result as CoreResult};
use inkspren_metal::cartridge::{self as ikv, harness, task_bench};
use inkspren_metal::engine::Engine;

fn model(settings: &CartridgeSettings) -> CoreResult<String> {
    let (path, _) = crate::cli::resolve_model_path(settings.model.as_deref().unwrap_or("auto"))?;
    Ok(path)
}

fn context(settings: &CartridgeSettings, default: usize) -> usize {
    settings.ctx.unwrap_or(default).max(64).div_ceil(64) * 64
}

fn effort(settings: &CartridgeSettings, default: f32) -> CoreResult<f32> {
    settings
        .effort
        .as_deref()
        .map_or(Ok(default), |value| Ok(effort_str(value).parse()?))
}

pub(super) fn pack(args: PackArgs, settings: CartridgeSettings) -> CoreResult<()> {
    let engine = Engine::load(&model(&settings)?, context(&settings, 16_384));
    let tk = Tokenizer::load(&engine.g);
    ikv::run_kv_pack(
        &engine,
        &tk,
        &args.input,
        &args.output,
        args.kv_bits.unwrap_or(3),
    )
}

pub(super) fn read(args: ReadArgs, settings: CartridgeSettings) -> CoreResult<()> {
    let question = settings.question()?;
    let engine = Engine::load(&model(&settings)?, context(&settings, 16_384));
    let tk = Tokenizer::load(&engine.g);
    ikv::run_kv_read(
        &engine,
        &tk,
        &args.ikv,
        settings.system.as_deref().unwrap_or_default(),
        &question,
        settings.max_tokens.unwrap_or(4096),
        args.seam.unwrap_or_default(),
        settings.temp.unwrap_or_default(),
    )
}

pub(super) fn check(settings: CartridgeSettings) -> CoreResult<()> {
    let engine = Engine::load(&model(&settings)?, context(&settings, 8192));
    let tk = Tokenizer::load(&engine.g);
    ikv::run_kv_pack_check(&engine, &tk, settings.max_tokens.unwrap_or(32));
    Ok(())
}

pub(super) fn task_bench(args: BenchArgs, settings: CartridgeSettings) -> CoreResult<()> {
    let opts = task_bench::TaskBenchOpts {
        max_new: settings.max_tokens.unwrap_or(256),
        top_k_pages: args.top_k_pages,
        effort: effort(&settings, 0.0)?,
        json_out: args.output,
        with_kv4: args.with_kv4,
    };
    let engine = Engine::load(&model(&settings)?, context(&settings, 36_864));
    let tk = Tokenizer::load(&engine.g);
    task_bench::run_task_bench(&engine, &tk, &opts);
    Ok(())
}

pub(super) fn harness(args: HarnessArgs, settings: CartridgeSettings) -> CoreResult<()> {
    let default_context = if args.dense { 32_768 } else { 262_144 };
    let opts = harness::HarnessOpts {
        workdir: args.dir,
        shadow_dir: args.shadow,
        model: model(&settings)?,
        ctx: context(&settings, default_context),
        ctx_set: settings.ctx.is_some(),
        max_new: settings.max_tokens.unwrap_or(8192),
        kv_bits: args.kv_bits,
        pool_bits: args.pool_bits,
        effort: effort(&settings, 0.1)?,
        temp: harness::resolve_tui_temp(settings.temp.unwrap_or_default(), settings.temp.is_some()),
        top_p: settings.top_p.unwrap_or(harness::INKLING_DEFAULT_TOP_P),
        strict_edits_only: args.strict_edits_only,
        sandbox: args
            .sandbox
            .unwrap_or_else(harness::sandbox_exec_available),
        no_tools: args.no_tools,
        no_ikv: args.no_ikv,
        no_slice_ikv: args.no_slice_ikv,
        no_shadow: args.no_shadow,
        plain: args.plain,
        sparse: !args.dense,
        top_k_pages: args.top_k_pages,
    };
    harness::run_harness(opts);
    Ok(())
}
