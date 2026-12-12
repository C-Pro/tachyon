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
