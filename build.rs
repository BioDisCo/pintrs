fn main() {
    // Embedded CPython in a test executable may live outside the system
    // loader path (e.g. pyenv). Wheels must never inherit the build host's path.
    if cfg!(feature = "extension-module") || std::env::var_os("CARGO_CFG_UNIX").is_none() {
        return;
    }
    let python = pyo3_build_config::get();
    if let Some(dir) = &python.lib_dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
