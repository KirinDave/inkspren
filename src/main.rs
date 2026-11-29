mod cli;

fn main() -> std::process::ExitCode {
    cli::init_tracing();
    match cli::main() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let reported = matches!(
                error.downcast_ref::<cli::startup::StartupError>(),
                Some(cli::startup::StartupError::Reported)
            );
            if !reported {
                eprintln!("Error: {error}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}
