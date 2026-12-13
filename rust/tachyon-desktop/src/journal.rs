//! A session's numbered event log, read by any number of clients: each asks
//! for the events after the last number it saw and may wait for one. The
//! window, the phone app and a phone browser read the same session this way,
//! and a reader that dropped off reads on where it stopped. Both the ACP host
//! (agents on a computer) and the phone's own agent loop keep one.

use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Events kept; a reader further behind is told of the gap.
const KEEP: usize = 50_000;

#[derive(Default)]
pub struct Journal {
    log: Mutex<Log>,
    changed: tokio::sync::Notify,
}

#[derive(Default)]
struct Log {
    /// Number of the first event kept.
    first: u64,
    events: VecDeque<Value>,
}

impl Journal {
    pub fn emit(&self, ev: Value) {
        {
            let mut log = self.log.lock().unwrap();
            log.events.push_back(ev);
            if log.events.len() > KEEP {
                log.events.pop_front();
                log.first += 1;
            }
        }
        self.changed.notify_waiters();
    }

    /// Puts `ev` before every event so far: what a session opened with,
    /// which only becomes known after the agent has already said things.
    pub fn first(&self, ev: Value) {
        self.log.lock().unwrap().events.push_front(ev);
        self.changed.notify_waiters();
    }

    /// The events numbered `after` and up: `events`, `next` (the number to
    /// ask for next), `gap` (some were dropped), and the session's `busy`
    /// and `ended`.
    pub fn since(&self, after: u64, busy: bool, ended: bool) -> Value {
        let log = self.log.lock().unwrap();
        let from = after.max(log.first);
        let skip = (from - log.first) as usize;
        let events: Vec<Value> = log.events.iter().skip(skip).cloned().collect();
        json!({
            "events": events,
            "next": log.first + log.events.len() as u64,
            "gap": after < log.first,
            "busy": busy,
            "ended": ended,
        })
    }

    /// As [`Journal::since`], waiting up to `limit` for an event while there
    /// is none and the session has not ended. `state` gives `busy` and
    /// `ended`.
    pub async fn wait(
        &self,
        after: u64,
        limit: Duration,
        state: impl Fn() -> (bool, bool),
    ) -> Value {
        let end = Instant::now() + limit;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let (busy, ended) = state();
            let r = self.since(after, busy, ended);
            let now = Instant::now();
            if r["events"].as_array().is_some_and(|e| !e.is_empty()) || ended || now >= end {
                return r;
            }
            let _ = tokio::time::timeout(end - now, changed).await;
        }
    }
}

/// Seconds since the Unix epoch, for event times.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_gets_what_it_missed_and_waits_for_more() {
        let j = Journal::default();
        j.emit(json!({ "kind": "a" }));
        j.emit(json!({ "kind": "b" }));
        j.first(json!({ "kind": "opened" }));
        let all = j.since(0, false, false);
        let kinds: Vec<&str> = all["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["opened", "a", "b"]);
        assert_eq!(all["next"], 3);
        assert_eq!(j.since(2, false, false)["events"][0]["kind"], "b");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let t = Instant::now();
        let none = rt.block_on(j.wait(3, Duration::from_millis(100), || (true, false)));
        assert!(
            none["events"].as_array().unwrap().is_empty()
                && t.elapsed() >= Duration::from_millis(100)
        );
        assert_eq!(none["busy"], true);
        // An ended session answers at once.
        let t = Instant::now();
        rt.block_on(j.wait(3, Duration::from_secs(5), || (false, true)));
        assert!(t.elapsed() < Duration::from_secs(1));
    }
}
