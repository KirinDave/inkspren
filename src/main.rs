mod cli;

fn main() -> std::process::ExitCode {
    let _ = jane_eyre::config::HookBuilder::default()
        .display_env_section(false)
        .install();
    cli::init_tracing();
    match cli::main() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(report) => {
            let reported = matches!(
                report.downcast_ref::<cli::startup::StartupError>(),
                Some(cli::startup::StartupError::Reported)
            );
            if !reported {
                eprintln!("Error: {report:?}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}
