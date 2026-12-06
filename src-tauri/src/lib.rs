use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{AppHandle, Manager, RunEvent, State};
use tauri_plugin_dialog::{DialogExt, FilePath};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const ENGINE_HOST: &str = "127.0.0.1";
const ENGINE_PORT: u16 = 8420;

#[derive(Default)]
struct SidecarState {
    child: Mutex<Option<Child>>,
    last_error: Mutex<Option<String>>,
}

#[derive(Serialize)]
struct SidecarStatus {
    running: bool,
    pid: Option<u32>,
    engine_url: String,
    last_error: Option<String>,
}

fn find_workspace_root(app: &AppHandle) -> PathBuf {
    if let Ok(exe_path) = std::env::current_exe() {
        for ancestor in exe_path.ancestors() {
            if ancestor.join("engine").join("main.py").exists() {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("engine").join("main.py").exists() {
                return ancestor.to_path_buf();
            }
        }
    }
    app.path()
        .resource_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_python_executable(root: &Path) -> PathBuf {
    let venv_win = root.join(".venv").join("Scripts").join("python.exe");
    if venv_win.exists() {
        return venv_win;
    }
    let venv_unix = root.join(".venv").join("bin").join("python");
    if venv_unix.exists() {
        return venv_unix;
    }
    PathBuf::from("python")
}

fn spawn_python_sidecar(app: &AppHandle) -> Result<Child, String> {
    let root = find_workspace_root(app);
    let python_exe = resolve_python_executable(&root);

    let mut cmd = Command::new(&python_exe);
    cmd.current_dir(&root)
        .args([
            "-m",
            "uvicorn",
            "engine.main:app",
            "--host",
            ENGINE_HOST,
            "--port",
            &ENGINE_PORT.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn().map_err(|err| {
        format!(
            "Failed to start Python sidecar ({}) in {}: {}",
            python_exe.display(),
            root.display(),
            err
        )
    })
}

fn terminate_sidecar(state: &SidecarState) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[tauri::command]
fn get_engine_url() -> String {
    format!("http://{ENGINE_HOST}:{ENGINE_PORT}")
}

#[tauri::command]
fn get_sidecar_status(state: State<'_, SidecarState>) -> SidecarStatus {
    let mut running = false;
    let mut pid = None;
    if let Ok(mut guard) = state.child.lock() {
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => {
                    running = true;
                    pid = Some(child.id());
                }
                _ => {
                    *guard = None;
                }
            }
        }
    }
    let last_error = state
        .last_error
        .lock()
        .ok()
        .and_then(|g| g.clone());

    SidecarStatus {
        running,
        pid,
        engine_url: get_engine_url(),
        last_error,
    }
}

#[tauri::command]
fn restart_sidecar(app: AppHandle, state: State<'_, SidecarState>) -> Result<SidecarStatus, String> {
    terminate_sidecar(&state);
    match spawn_python_sidecar(&app) {
        Ok(child) => {
            let pid = child.id();
            if let Ok(mut guard) = state.child.lock() {
                *guard = Some(child);
            }
            if let Ok(mut err_guard) = state.last_error.lock() {
                *err_guard = None;
            }
            Ok(SidecarStatus {
                running: true,
                pid: Some(pid),
                engine_url: get_engine_url(),
                last_error: None,
            })
        }
        Err(err) => {
            if let Ok(mut err_guard) = state.last_error.lock() {
                *err_guard = Some(err.clone());
            }
            Err(err)
        }
    }
}

#[tauri::command]
fn pick_video_file(app: AppHandle) -> Option<String> {
    let picked = app
        .dialog()
        .file()
        .add_filter("Video & Audio Files", &["mp4", "mkv", "mov", "webm", "avi", "wav", "mp3"])
        .blocking_pick_file();

    picked.and_then(|fp| match fp {
        FilePath::Path(path_buf) => Some(path_buf.to_string_lossy().to_string()),
        FilePath::Url(url) => url.to_file_path().ok().map(|p| p.to_string_lossy().to_string()),
    })
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(SidecarState::default())
        .setup(|app| {
            let handle = app.handle();
            let state = app.state::<SidecarState>();
            match spawn_python_sidecar(handle) {
                Ok(child) => {
                    if let Ok(mut guard) = state.child.lock() {
                        *guard = Some(child);
                    }
                }
                Err(err) => {
                    if let Ok(mut err_guard) = state.last_error.lock() {
                        *err_guard = Some(err);
                    }
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_engine_url,
            get_sidecar_status,
            restart_sidecar,
            pick_video_file
        ])
        .build(tauri::generate_context!())
        .expect("error while building DubForge Tauri application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            let state = app_handle.state::<SidecarState>();
            terminate_sidecar(&state);
        }
    });
}
