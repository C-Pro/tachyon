//! Tachy: the phone agent in a bubble over other apps. The bubble, the screen
//! and the taps are `TachyService.kt`, an accessibility service; this side
//! carries what the bubble says to an agent session opened for it and the
//! session's answer, questions and progress back. It goes through the same
//! calls as the Agent tab, so Tachy's session, with its tool cards, shows
//! there too.

use crate::phone_agent::{Agents, Device, level};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The session the bubble talks to, if one is open.
type Current = Arc<Mutex<Option<u32>>>;

/// Waits for the bubble's messages and answers them, for as long as the app
/// runs. While the accessibility service is off the wait just comes back
/// empty every so often.
pub async fn run(agents: Agents, device: Device) {
    let current: Current = Arc::new(Mutex::new(None));
    loop {
        let d = device.clone();
        let ev = match tokio::task::spawn_blocking(move || d("petNext", json!({}))).await {
            Ok(Ok(v)) => v,
            // No plugin to ask (it loads with the window): try again later.
            _ => {
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        let key = *current.lock().unwrap();
        // The bubble keeps the thinking level and sends it with each message.
        let thinking = level(ev["thinking"].as_str()).unwrap_or("off");
        match ev["kind"].as_str().unwrap_or_default() {
            "say" => {
                let text = ev["text"].as_str().unwrap_or_default().trim().to_string();
                if text.is_empty() {
                    continue;
                }
                if let Err(e) = say(&agents, &device, &current, &ev, &text).await {
                    show(
                        &device,
                        json!({ "user": text, "text": "", "status": e, "busy": false }),
                    );
                }
            }
            "answer" => {
                if let Some(key) = key {
                    let body = json!({ "key": key, "id": ev["id"], "option": ev["option"] });
                    let _ = agents.http("POST", "/agent/answer", &body).await;
                }
            }
            "stop" => {
                if let Some(key) = key {
                    let _ = agents
                        .http("POST", "/agent/cancel", &json!({ "key": key }))
                        .await;
                }
            }
            // The panel's row of choices: the phone's model, how long it thinks.
            "choices" => choices(&device, &agents, thinking, ""),
            "option" => {
                let value = ev["value"].as_str().unwrap_or_default();
                let done = match ev["option"].as_str().unwrap_or_default() {
                    "model" => agents.choose(value),
                    // Without a session the level waits for the next one to open.
                    "thinking" => match key {
                        Some(key) => {
                            let body =
                                json!({ "key": key, "option": "thinking", "value": thinking });
                            agents
                                .http("POST", "/agent/option", &body)
                                .await
                                .map(|_| ())
                        }
                        None => Ok(()),
                    },
                    o => Err(format!("Tachy has no choice {o}.")),
                };
                choices(&device, &agents, thinking, &done.err().unwrap_or_default());
            }
            "new" => {
                if let Some(key) = current.lock().unwrap().take() {
                    let agents = agents.clone();
                    tokio::spawn(async move {
                        let _ = agents
                            .http("POST", "/agent/close", &json!({ "key": key }))
                            .await;
                    });
                }
                show(
                    &device,
                    json!({ "user": "", "text": "", "status": "", "busy": false }),
                );
            }
            _ => {}
        }
    }
}

/// Sends the bubble's message to its session, opening one first if there is
/// none or the last one ended.
async fn say(
    agents: &Agents,
    device: &Device,
    current: &Current,
    ev: &Value,
    text: &str,
) -> Result<(), String> {
    let open = *current.lock().unwrap();
    let alive = match open {
        Some(key) => agents
            .http("GET", "/agent/sessions", &json!({}))
            .await?
            .as_array()
            .is_some_and(|all| all.iter().any(|s| s["key"] == key && s["ended"] != true)),
        None => false,
    };
    let key = match (open, alive) {
        (Some(key), true) => key,
        _ => {
            show(
                device,
                json!({ "user": text, "text": "", "status": "Waking up", "busy": true }),
            );
            let thinking = level(ev["thinking"].as_str()).unwrap_or("off");
            let body = json!({ "pet": true, "now": ev["now"], "thinking": thinking });
            let opened = agents.http("POST", "/agent/open", &body).await?;
            let key = opened["key"].as_u64().ok_or("The session did not open.")? as u32;
            *current.lock().unwrap() = Some(key);
            tokio::spawn(follow(agents.clone(), device.clone(), current.clone(), key));
            key
        }
    };
    agents
        .http(
            "POST",
            "/agent/prompt",
            &json!({ "key": key, "text": text }),
        )
        .await?;
    Ok(())
}

/// What the bubble shows of a session, rebuilt from its events: the last
/// message, the answer to it, what the agent does now, and an open question.
#[derive(Default)]
struct View {
    user: String,
    text: String,
    status: String,
    ask: Value,
    /// A tool runs, rather than the model thinking or writing.
    working: bool,
}

impl View {
    fn take(&mut self, e: &Value) {
        let u = &e["update"];
        match e["kind"].as_str().unwrap_or_default() {
            "prompt" => {
                self.user = e["text"].as_str().unwrap_or_default().to_string();
                self.text.clear();
                self.status = "Thinking".into();
                self.working = false;
            }
            "status" => {
                self.status = e["text"].as_str().unwrap_or_default().to_string();
                self.working = false;
            }
            "update" => match u["sessionUpdate"].as_str().unwrap_or_default() {
                "agent_message_chunk" => {
                    self.text
                        .push_str(u["content"]["text"].as_str().unwrap_or_default());
                    self.working = false;
                }
                "tool_call" => {
                    self.status = u["title"].as_str().unwrap_or_default().to_string();
                    self.working = true;
                }
                _ => {}
            },
            "permission" => {
                self.ask = json!({
                    "id": e["id"],
                    "title": e["toolCall"]["title"],
                    "options": e["options"],
                });
            }
            "answered" => self.ask = Value::Null,
            "note" if e["level"] == "err" => {
                self.status = e["text"].as_str().unwrap_or_default().to_string()
            }
            "turn" => {
                self.ask = Value::Null;
                self.working = false;
                self.status = e["error"].as_str().unwrap_or_default().to_string();
            }
            _ => {}
        }
    }
}

/// Follows a session's events and mirrors them on the bubble until the
/// session ends or the bubble moves on to another.
async fn follow(agents: Agents, device: Device, current: Current, key: u32) {
    let mut after = 0;
    let mut view = View::default();
    loop {
        if *current.lock().unwrap() != Some(key) {
            return;
        }
        let Ok(r) = agents
            .http(
                "GET",
                &format!("/agent/events?key={key}&after={after}"),
                &json!({}),
            )
            .await
        else {
            return;
        };
        after = r["next"].as_u64().unwrap_or(after);
        let events = r["events"].as_array().cloned().unwrap_or_default();
        if events.is_empty() && r["ended"] != true {
            continue;
        }
        for e in &events {
            view.take(e);
        }
        if *current.lock().unwrap() != Some(key) {
            return;
        }
        show(
            &device,
            json!({ "user": view.user, "text": view.text.trim(), "status": view.status,
                    "busy": r["busy"] == true, "ask": view.ask, "working": view.working }),
        );
        if r["ended"] == true {
            return;
        }
        // Tokens come one by one: let a few gather before the next repaint.
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

fn choices(device: &Device, agents: &Agents, thinking: &str, error: &str) {
    let view = json!({ "choices": agents.choices(thinking), "error": error });
    let d = device.clone();
    tokio::task::spawn_blocking(move || d("petChoices", view));
}

fn show(device: &Device, view: Value) {
    let d = device.clone();
    // The bubble answers at once; a missing one is no error here.
    tokio::task::spawn_blocking(move || d("petShow", view));
}

/// The Agent tab's Tachy card: whether the accessibility service is on, and
/// the ways to turn it on or show the bubble again.
#[tauri::command]
pub async fn phone_pet(action: String) -> Result<Value, String> {
    let cmd = match action.as_str() {
        "state" => "petState",
        "settings" => "petSettings",
        "show" => "petWake",
        _ => return Err(format!("Tachy has no {action}.")),
    };
    tokio::task::spawn_blocking(move || crate::device::call(cmd, json!({})))
        .await
        .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Event;
    use crate::phone_agent::{Model, Sink, Usage};
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;

    struct Scripted(Mutex<Vec<&'static str>>);

    impl Model for Scripted {
        fn answer(
            &self,
            _id: u64,
            _messages: Vec<Value>,
            _t: &str,
            send: Sink,
        ) -> Pin<Box<dyn Future<Output = Result<Usage, String>> + Send>> {
            let next = self.0.lock().unwrap().remove(0);
            Box::pin(async move {
                send(Event::Delta {
                    content: next.into(),
                    reasoning: String::new(),
                });
                Ok(Usage::default())
            })
        }
        fn stop(&self, _id: u64) {}
        fn missing(&self) -> Option<String> {
            None
        }
        fn name(&self) -> String {
            "scripted".into()
        }
    }

    /// The bubble says something; the agent looks at the screen, asks to tap,
    /// the bubble allows it, and the answer comes back to the bubble.
    #[test]
    fn the_bubble_talks_to_a_session_that_uses_the_screen() {
        let dir = std::env::temp_dir().join(format!("tachy-{}", std::process::id()));
        let model = Arc::new(Scripted(Mutex::new(vec![
            "<tool_call>\n<function=screen_read>\n</function>\n</tool_call>",
            "<tool_call>\n<function=screen_tap>\n<parameter=element>\n2\n</parameter>\n</function>\n</tool_call>",
            "I opened the new note.",
        ])));
        let inbox: Arc<Mutex<VecDeque<Value>>> = Arc::new(Mutex::new(VecDeque::from([
            json!({ "kind": "say", "text": "make a note" }),
        ])));
        let shown: Arc<Mutex<Vec<Value>>> = Arc::default();
        let acts: Arc<Mutex<Vec<Value>>> = Arc::default();
        let (i, sh, ac) = (inbox.clone(), shown.clone(), acts.clone());
        let device: Device = Arc::new(move |cmd, a| match cmd {
            "petNext" => {
                for _ in 0..20 {
                    if let Some(e) = i.lock().unwrap().pop_front() {
                        return Ok(e);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Ok(json!({ "kind": "idle" }))
            }
            "petShow" => {
                sh.lock().unwrap().push(a);
                Ok(json!({}))
            }
            "screen" => {
                Ok(json!({ "screen": "App: Notes\n[1] Text \"Notes\"\n[2] Button \"New note\"" }))
            }
            "screenAct" => {
                ac.lock().unwrap().push(a);
                Ok(json!({ "done": "Tapped [2].", "screen": "App: Notes\n[1] Field \"Title\"" }))
            }
            _ => Err("no".into()),
        });
        let agents = Agents::new(model, device.clone(), dir);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            tokio::spawn(run(agents.clone(), device));
            let mut answered = false;
            for _ in 0..400 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                let last = shown.lock().unwrap().last().cloned().unwrap_or_default();
                if !answered && last["ask"]["id"].is_string() {
                    assert_eq!(last["ask"]["title"], "Tap [2]");
                    inbox.lock().unwrap().push_back(json!({ "kind": "answer", "id": last["ask"]["id"], "option": "allow_once" }));
                    answered = true;
                }
                if last["text"] == "I opened the new note." && last["busy"] == false {
                    break;
                }
            }
            let last = shown.lock().unwrap().last().cloned().unwrap();
            assert_eq!(last["text"], "I opened the new note.", "{:?}", shown.lock().unwrap());
            assert_eq!((last["user"].as_str(), last["busy"].as_bool()), (Some("make a note"), Some(false)));
            assert!(answered);
            let sessions = agents.http("GET", "/agent/sessions", &json!({})).await.unwrap();
            assert_eq!(sessions[0]["pet"], true);
            assert_eq!(sessions[0]["title"], "Tachy");
        });
        let acts = acts.lock().unwrap();
        assert_eq!(
            (acts[0]["action"].as_str(), acts[0]["element"].as_u64()),
            (Some("tap"), Some(2))
        );
    }

    /// The panel's row: the phone's models and a switch between them, and a
    /// level set before a session opens is the one it then thinks at.
    #[test]
    fn the_bubble_picks_the_model_and_how_long_it_thinks() {
        struct Pick(Mutex<String>);
        impl Model for Pick {
            fn answer(
                &self,
                _id: u64,
                _messages: Vec<Value>,
                thinking: &str,
                send: Sink,
            ) -> Pin<Box<dyn Future<Output = Result<Usage, String>> + Send>> {
                let said = format!("{} thinks {thinking}", self.current());
                Box::pin(async move {
                    send(Event::Delta {
                        content: said,
                        reasoning: String::new(),
                    });
                    Ok(Usage::default())
                })
            }
            fn stop(&self, _id: u64) {}
            fn missing(&self) -> Option<String> {
                None
            }
            fn name(&self) -> String {
                "pick".into()
            }
            fn models(&self) -> Vec<(String, String)> {
                vec![("a".into(), "A".into()), ("b".into(), "B".into())]
            }
            fn current(&self) -> String {
                self.0.lock().unwrap().clone()
            }
            fn choose(&self, id: &str) -> Result<(), String> {
                if id != "a" && id != "b" {
                    return Err(format!("No model {id}."));
                }
                *self.0.lock().unwrap() = id.into();
                Ok(())
            }
        }
        let dir = std::env::temp_dir().join(format!("tachy-pick-{}", std::process::id()));
        let inbox: Arc<Mutex<VecDeque<Value>>> = Arc::new(Mutex::new(VecDeque::from([
            json!({ "kind": "choices", "thinking": "medium" }),
            json!({ "kind": "option", "option": "model", "value": "b", "thinking": "medium" }),
            json!({ "kind": "option", "option": "model", "value": "z", "thinking": "medium" }),
            json!({ "kind": "option", "option": "thinking", "value": "high", "thinking": "high" }),
            json!({ "kind": "say", "text": "hi", "thinking": "high" }),
        ])));
        let shown: Arc<Mutex<Vec<Value>>> = Arc::default();
        let picked: Arc<Mutex<Vec<Value>>> = Arc::default();
        let (i, sh, pk) = (inbox.clone(), shown.clone(), picked.clone());
        let device: Device = Arc::new(move |cmd, a| match cmd {
            "petNext" => {
                for _ in 0..20 {
                    if let Some(e) = i.lock().unwrap().pop_front() {
                        return Ok(e);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Ok(json!({ "kind": "idle" }))
            }
            "petShow" => {
                sh.lock().unwrap().push(a);
                Ok(json!({}))
            }
            "petChoices" => {
                pk.lock().unwrap().push(a);
                Ok(json!({}))
            }
            _ => Err("no".into()),
        });
        let agents = Agents::new(Arc::new(Pick(Mutex::new("a".into()))), device.clone(), dir);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            tokio::spawn(run(agents.clone(), device));
            for _ in 0..400 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                let last = shown.lock().unwrap().last().cloned().unwrap_or_default();
                if last["busy"] == false && !last["text"].as_str().unwrap_or_default().is_empty() {
                    break;
                }
            }
        });
        let last = shown.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last["text"], "b thinks high", "{:?}", shown.lock().unwrap());
        let picked = picked.lock().unwrap();
        let pick = |n: usize, id: &str| {
            let c = picked[n]["choices"].as_array().unwrap().iter();
            c.clone().find(|o| o["id"] == id).unwrap()["currentValue"].clone()
        };
        assert_eq!(
            (pick(0, "model"), pick(0, "thinking")),
            (json!("a"), json!("medium"))
        );
        assert_eq!(
            picked[0]["choices"][0]["options"].as_array().unwrap().len(),
            2
        );
        assert_eq!(
            (pick(1, "model"), picked[1]["error"].clone()),
            (json!("b"), json!(""))
        );
        assert_eq!(
            (pick(2, "model"), picked[2]["error"].clone()),
            (json!("b"), json!("No model z."))
        );
        assert_eq!(pick(3, "thinking"), json!("high"));
    }
}
