//! The phone's own abilities for its agent: where it is, its battery, and
//! speech, through `DevicePlugin.kt`. Elsewhere every call says the phone has
//! no such thing.

#![cfg_attr(not(target_os = "android"), allow(dead_code))]

use serde_json::Value;

#[cfg(target_os = "android")]
static HANDLE: std::sync::OnceLock<tauri::plugin::PluginHandle<tauri::Wry>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "android")]
pub fn init() -> tauri::plugin::TauriPlugin<tauri::Wry> {
    tauri::plugin::Builder::new("device")
        .setup(|_app, api| {
            let handle = api.register_android_plugin("me.getjump.tachyon", "DevicePlugin")?;
            let _ = HANDLE.set(handle);
            Ok(())
        })
        .build()
}

/// A line in the system log: logcat, tag `tachyon`, on Android; stderr
/// elsewhere.
pub fn log(line: &str) {
    #[cfg(target_os = "android")]
    {
        use std::ffi::{CString, c_char};
        #[link(name = "log")]
        unsafe extern "C" {
            fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
        }
        let text = CString::new(line.replace('\0', " ")).unwrap_or_default();
        // SAFETY: both strings end in NUL and outlive the call; 4 is ANDROID_LOG_INFO.
        unsafe { __android_log_write(4, c"tachyon".as_ptr(), text.as_ptr()) };
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("tachyon: {line}");
}

/// Dictation on the phone: `start` listens with Tachy's ears (the voice
/// downloaded on the Models tab, or the phone's recognizer) and answers with
/// `{text}` once the user stops talking or `stop` is called.
#[tauri::command]
pub async fn phone_dictate(action: String) -> Result<Value, String> {
    let cmd = match action.as_str() {
        "start" => "dictate",
        "stop" => "dictateStop",
        _ => return Err(format!("Dictation has no {action}.")),
    };
    tokio::task::spawn_blocking(move || call(cmd, Value::Null))
        .await
        .map_err(|e| e.to_string())?
}

/// Runs `command` of the plugin and returns its answer. Blocks until
/// Android answers, which for a location can take a while; call it off the
/// async runtime.
pub fn call(command: &str, args: Value) -> Result<Value, String> {
    #[cfg(target_os = "android")]
    {
        let handle = HANDLE.get().ok_or("The device plugin did not load.")?;
        handle
            .run_mobile_plugin::<Value>(command, args)
            .map_err(|e| e.to_string())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (command, args);
        Err("Only the Android app can do that.".into())
    }
}

/// The setup page: `state` of what the app may do, `ask` for a permission
/// (Android's own question), `open` the settings page with a switch.
#[tauri::command]
pub async fn phone_setup(action: String, what: Option<String>) -> Result<Value, String> {
    let cmd = match action.as_str() {
        "state" => "setupState",
        "ask" => "setupAsk",
        "open" => "setupOpen",
        _ => return Err(format!("Setup has no {action}.")),
    };
    let args = serde_json::json!({ "what": what.unwrap_or_default() });
    tokio::task::spawn_blocking(move || call(cmd, args))
        .await
        .map_err(|e| e.to_string())?
}
