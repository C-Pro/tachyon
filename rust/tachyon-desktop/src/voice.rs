//! Tachy's voice models: one that hears (speech to text, behind Silero's
//! speech detector) and one that speaks (text to speech), run by sherpa-onnx
//! on the phone (`TachyVoice.kt`) and on the computer (`voice_engine.rs`).
//! They download like the phone's chat models: pinned to a commit, each file
//! checked against its SHA-256, a broken download resumed. No choice means
//! the system's own recognizer and voice.
//!
//! sherpa-onnx stays at 1.13: 2.0 dropped espeak-ng, which the Piper and
//! Kokoro voices need to turn text into phonemes.

use crate::local::{Progress, fetch_file, free_space, with_suffix};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::State;
use tauri::ipc::Channel;

type Res<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Listen,
    Speak,
}

/// A file of a voice: where it is on Hugging Face and the name it is kept
/// under in the voice's folder.
pub struct File {
    repo: &'static str,
    revision: &'static str,
    path: &'static str,
    keep: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const fn file(
    repo: &'static str,
    revision: &'static str,
    path: &'static str,
    bytes: u64,
    sha256: &'static str,
) -> File {
    File {
        repo,
        revision,
        path,
        keep: path,
        bytes,
        sha256,
    }
}

pub struct Voice {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: Kind,
    /// Languages, as the list shows them.
    pub langs: &'static str,
    pub about: &'static str,
    pub license: &'static str,
    /// sherpa-onnx's model family: `transducer`, `whisper`, `piper`, `kokoro`.
    pub engine: &'static str,
    /// What the engine needs, by role, as files (or a folder) of the voice.
    roles: &'static [(&'static str, &'static str)],
    files: &'static [File],
    speaker: i32,
    /// A recording of the voice to play before it is downloaded.
    sample: Option<&'static File>,
}

/// The speech detector every listening voice uses: it cuts the microphone's
/// stream into phrases, so the recognizer runs once per phrase.
const VAD_REPO: &str = "onnx-community/silero-vad";
const VAD: File = File {
    repo: VAD_REPO,
    revision: "e71cae966052b992a7eca6b17738916ce0eca4ec",
    path: "onnx/model.onnx",
    keep: "silero_vad.onnx",
    bytes: 2_243_022,
    sha256: "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
};
const VAD_DIR: &str = "vad";

const GIGAAM: &str = "csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28";
const GIGAAM_REV: &str = "963201ca6ea635f0c37efa8b1d1ab62f9b47cdb1";
const WHISPER: &str = "csukuangfj/sherpa-onnx-whisper-small";
const WHISPER_REV: &str = "8f3c18b358db4d1f2fc1eae49d75cd20989e4309";
const DMITRI: &str = "csukuangfj/vits-piper-ru_RU-dmitri-medium";
const DMITRI_REV: &str = "51cc3e9ea521e33ef3771f11e02b29ecb42a91f1";
const DENIS: &str = "csukuangfj/vits-piper-ru_RU-denis-medium";
const DENIS_REV: &str = "1e2f78fc13100abc60bf56264dc2ee254b4c5f8e";
const KOKORO: &str = "csukuangfj/kokoro-int8-multi-lang-v1_1";
const KOKORO_REV: &str = "1355334be009ccce397060ee639a874137a128fa";
// Piper's own recordings of its voices: a voice can be heard before it is
// downloaded.
const PIPER_VOICES: &str = "rhasspy/piper-voices";
const PIPER_VOICES_REV: &str = "787e2bde51f316fdd6727dbe37b765f37c766413";
const DMITRI_SAMPLE: File = file(
    PIPER_VOICES,
    PIPER_VOICES_REV,
    "ru/ru_RU/dmitri/medium/samples/speaker_0.mp3",
    69_781,
    "9b1c2f9a61b7fe8ab4abce0afb4e80b0f3d8b05b3a0bd05956f775f3713bb7a9",
);
const DENIS_SAMPLE: File = file(
    PIPER_VOICES,
    PIPER_VOICES_REV,
    "ru/ru_RU/denis/medium/samples/speaker_0.mp3",
    75_250,
    "e41b492e408aa93958b19f6cbbdd28c5ae592f40861ba8d97d0d6e30432d5095",
);

// The espeak-ng data a voice reads for its language, out of the 300 files the
// repos carry for every language espeak knows.
const PHON: [(&str, u64, &str); 4] = [
    (
        "espeak-ng-data/phontab",
        55_796,
        "886f3fa402cb0ba73d483aa8ad000af47a6b7cc06293c75a97913fba68a530f6",
    ),
    (
        "espeak-ng-data/phonindex",
        39_074,
        "3ca7b8fa3b42624e4b0f152707e7a39245fce569aa99ea47c055d9e622fcf0c4",
    ),
    (
        "espeak-ng-data/phondata",
        550_424,
        "4e0288957874029a8c3c9f41a8f517ad4bf18127046decbdd4b9d1d6807ce3a3",
    ),
    (
        "espeak-ng-data/intonations",
        2040,
        "3f8af65fd3eda9759a10f021d61361c120871f463515229c925995c7f90918cc",
    ),
];

macro_rules! espeak {
    ($repo:expr, $rev:expr) => {
        [
            file($repo, $rev, PHON[0].0, PHON[0].1, PHON[0].2),
            file($repo, $rev, PHON[1].0, PHON[1].1, PHON[1].2),
            file($repo, $rev, PHON[2].0, PHON[2].1, PHON[2].2),
            file($repo, $rev, PHON[3].0, PHON[3].1, PHON[3].2),
        ]
    };
}

const RU_DICT: (&str, u64, &str) = (
    "espeak-ng-data/ru_dict",
    8_532_392,
    "f0f6181bbbf9e53cd1e8f9d26bde8fc62119c4f78181948f961cb29866e5e585",
);
const RU_LANG: (&str, u64, &str) = (
    "espeak-ng-data/lang/zle/ru",
    57,
    "9f52d00a279aaeaa45a786b4fd3a98b34e95fedbf823f8cdb9fecc1339751d3a",
);

const fn piper_files(
    repo: &'static str,
    rev: &'static str,
    model: &'static str,
    model_sha: &'static str,
    json: &'static str,
    json_bytes: u64,
    json_sha: &'static str,
) -> [File; 9] {
    let [a, b, c, d] = espeak!(repo, rev);
    [
        file(repo, rev, model, 63_201_422, model_sha),
        file(repo, rev, json, json_bytes, json_sha),
        file(
            repo,
            rev,
            "tokens.txt",
            907,
            "2619c1a9de1bcf928162f40c583caf39368cfd6b2340c7bcad51dc634411ec36",
        ),
        a,
        b,
        c,
        d,
        file(repo, rev, RU_DICT.0, RU_DICT.1, RU_DICT.2),
        file(repo, rev, RU_LANG.0, RU_LANG.1, RU_LANG.2),
    ]
}

const DMITRI_FILES: [File; 9] = piper_files(
    DMITRI,
    DMITRI_REV,
    "ru_RU-dmitri-medium.onnx",
    "9d6319458fe67d443586aa2c2fe99b6f0d8b92ac9496168204442ef93d6b64e6",
    "ru_RU-dmitri-medium.onnx.json",
    4824,
    "667ef3117bc642c2892dff7690d8bdc8ca4228aeaa783b2dc1416df632855e0d",
);
const DENIS_FILES: [File; 9] = piper_files(
    DENIS,
    DENIS_REV,
    "ru_RU-denis-medium.onnx",
    "f0129d8cbd0fef7df16a101d0cd302b25a8fd8bbda7b11af885b1e9f3e974dcf",
    "ru_RU-denis-medium.onnx.json",
    4823,
    "831c860dac0b5073eaa81610a0a638ec23d90a6cf8e5f871b4485c2cec3767c8",
);
const KOKORO_FILES: [File; 11] = {
    let [a, b, c, d] = espeak!(KOKORO, KOKORO_REV);
    [
        file(
            KOKORO,
            KOKORO_REV,
            "model.int8.onnx",
            114_203_914,
            "05d793700b0b507f760c183c0e39bdd6a97b43d32fdc7bf7b54a5179f1b11222",
        ),
        file(
            KOKORO,
            KOKORO_REV,
            "voices.bin",
            53_790_720,
            "e64a5a581d8c2a350d848f51c3121657cd83aa07ed6109172177345874a7244c",
        ),
        file(
            KOKORO,
            KOKORO_REV,
            "tokens.txt",
            1111,
            "931ab2df2400cd65d580a22402024c2347ced8ae9ea300e545144b1aacc48e14",
        ),
        file(
            KOKORO,
            KOKORO_REV,
            "lexicon-us-en.txt",
            5_956_885,
            "7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",
        ),
        a,
        b,
        c,
        d,
        file(
            KOKORO,
            KOKORO_REV,
            "espeak-ng-data/en_dict",
            166_944,
            "71bd330ba8a2e3e8076e631508208ef49449d6147c17b7bd2b4b1e1468292e35",
        ),
        file(
            KOKORO,
            KOKORO_REV,
            "espeak-ng-data/lang/gmw/en-US",
            257,
            "41534c2a22df5dd4f1052ff9e1a33a3ea7bff5a26b5c02bdad5ba8ddb7524704",
        ),
        file(
            KOKORO,
            KOKORO_REV,
            "espeak-ng-data/lang/gmw/en",
            140,
            "4605d5330801de3641c6e366d15f129ea1f5ffbce8722642aba01ace07ab9c83",
        ),
    ]
};

const PIPER_ROLES: [(&str, &str); 3] = [
    ("model", ".onnx"),
    ("tokens", "tokens.txt"),
    ("dataDir", "espeak-ng-data"),
];

pub const CATALOG: &[Voice] = &[
    Voice {
        id: "gigaam-v4",
        name: "GigaAM v4",
        kind: Kind::Listen,
        langs: "Russian, English",
        about: "Sber's recognizer, with punctuation. Fast on a phone.",
        license: "MIT",
        engine: "transducer",
        roles: &[
            ("encoder", "encoder.int8.onnx"),
            ("decoder", "decoder.onnx"),
            ("joiner", "joiner.onnx"),
            ("tokens", "tokens.txt"),
        ],
        files: &[
            file(
                GIGAAM,
                GIGAAM_REV,
                "encoder.int8.onnx",
                240_077_125,
                "fb46dc31e87e4984dae9a2505dceb2cb9bf7b45dc12992dd09425dc0a773ce9d",
            ),
            file(
                GIGAAM,
                GIGAAM_REV,
                "decoder.onnx",
                4_600_143,
                "af4b2b18119edd8886f7f1707e425fdf6d33b04fecee10694946c097b75073d2",
            ),
            file(
                GIGAAM,
                GIGAAM_REV,
                "joiner.onnx",
                2_712_927,
                "5dd00da87105cefba92ee239a04d6e1fdb8b22c3e8240223aa435da732828aee",
            ),
            file(
                GIGAAM,
                GIGAAM_REV,
                "tokens.txt",
                9982,
                "4af4f59269ff664ea6a55838b12fa0cb5e07bd5e019202b4d38b3fbc9275e923",
            ),
        ],
        speaker: 0,
        sample: None,
    },
    Voice {
        id: "whisper-small",
        name: "Whisper small",
        kind: Kind::Listen,
        langs: "99 languages",
        about: "OpenAI's recognizer; finds the language itself. Slower than GigaAM.",
        license: "MIT",
        engine: "whisper",
        roles: &[
            ("encoder", "small-encoder.int8.onnx"),
            ("decoder", "small-decoder.int8.onnx"),
            ("tokens", "small-tokens.txt"),
        ],
        files: &[
            file(
                WHISPER,
                WHISPER_REV,
                "small-encoder.int8.onnx",
                112_442_483,
                "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9",
            ),
            file(
                WHISPER,
                WHISPER_REV,
                "small-decoder.int8.onnx",
                262_226_114,
                "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee",
            ),
            file(
                WHISPER,
                WHISPER_REV,
                "small-tokens.txt",
                816_730,
                "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
            ),
        ],
        speaker: 0,
        sample: None,
    },
    Voice {
        id: "piper-ru-dmitri",
        name: "Dmitri",
        kind: Kind::Speak,
        langs: "Russian",
        about: "A Piper voice, male. Reads English words letter by letter.",
        license: "MIT; dataset CC0",
        engine: "piper",
        roles: &PIPER_ROLES,
        files: &DMITRI_FILES,
        speaker: 0,
        sample: Some(&DMITRI_SAMPLE),
    },
    Voice {
        id: "piper-ru-denis",
        name: "Denis",
        kind: Kind::Speak,
        langs: "Russian",
        about: "A Piper voice, male, lower. Reads English words letter by letter.",
        license: "MIT; dataset CC0",
        engine: "piper",
        roles: &PIPER_ROLES,
        files: &DENIS_FILES,
        speaker: 0,
        sample: Some(&DENIS_SAMPLE),
    },
    Voice {
        id: "kokoro-en",
        name: "Kokoro",
        kind: Kind::Speak,
        langs: "English",
        about: "Kokoro v1.1, voice Maple. Natural, larger and slower than Piper.",
        license: "Apache-2.0",
        engine: "kokoro",
        roles: &[
            ("model", "model.int8.onnx"),
            ("voices", "voices.bin"),
            ("tokens", "tokens.txt"),
            ("lexicon", "lexicon-us-en.txt"),
            ("dataDir", "espeak-ng-data"),
        ],
        files: &KOKORO_FILES,
        speaker: 0,
        sample: None,
    },
];

impl Voice {
    /// The files to download, the speech detector included for a listening
    /// voice.
    fn all_files(&self) -> Vec<&'static File> {
        let mut v: Vec<&'static File> = Vec::new();
        if self.kind == Kind::Listen {
            v.push(&VAD);
        }
        v.extend(self.files.iter());
        v
    }

    pub fn bytes(&self) -> u64 {
        self.all_files().iter().map(|f| f.bytes).sum()
    }
}

pub fn find(id: &str) -> Res<&'static Voice> {
    CATALOG
        .iter()
        .find(|v| v.id == id)
        .ok_or_else(|| format!("No voice {id}."))
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Prefs {
    listen: Option<String>,
    speak: Option<String>,
}

type Listener = Arc<dyn Fn(Value) + Send + Sync>;

#[derive(Clone)]
pub struct Voices(Arc<Inner>);

impl std::ops::Deref for Voices {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.0
    }
}

pub struct Inner {
    store: PathBuf,
    prefs_path: PathBuf,
    prefs: Mutex<Prefs>,
    http: reqwest::Client,
    download: Mutex<Option<(String, Arc<AtomicBool>)>>,
    changed: Mutex<Option<Listener>>,
}

impl Voices {
    /// Voices live in `store`; the choice in `voice.json` in `config`.
    pub fn new(store: PathBuf, config: &Path) -> Self {
        let prefs_path = config.join("voice.json");
        let prefs = std::fs::read(&prefs_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        Self(Arc::new(Inner {
            store,
            prefs_path,
            prefs: Mutex::new(prefs),
            http: crate::gguf_hub::client(),
            download: Mutex::new(None),
            changed: Mutex::new(None),
        }))
    }
}

impl Inner {
    /// Called with [`Inner::engine`] whenever what the engines should load
    /// changes, and once now.
    pub fn on_change(&self, f: impl Fn(Value) + Send + Sync + 'static) {
        let f: Listener = Arc::new(f);
        f(self.engine());
        *self.changed.lock().unwrap() = Some(f);
    }

    fn tell(&self) {
        let f = self.changed.lock().unwrap().clone();
        if let Some(f) = f {
            f(self.engine());
        }
    }

    fn path(&self, v: &Voice, f: &File) -> PathBuf {
        let dir = if f.repo == VAD_REPO { VAD_DIR } else { v.id };
        self.store.join(dir).join(f.keep)
    }

    fn have(&self, v: &Voice) -> u64 {
        v.all_files()
            .iter()
            .map(|f| {
                let p = self.path(v, f);
                match std::fs::metadata(&p) {
                    Ok(m) if m.len() == f.bytes => f.bytes,
                    _ => std::fs::metadata(with_suffix(&p, ".part"))
                        .map_or(0, |m| m.len().min(f.bytes)),
                }
            })
            .sum()
    }

    pub fn present(&self, v: &Voice) -> bool {
        v.all_files()
            .iter()
            .all(|f| std::fs::metadata(self.path(v, f)).is_ok_and(|m| m.len() == f.bytes))
    }

    /// The chosen voice of `kind`, if it is downloaded.
    pub fn chosen(&self, kind: Kind) -> Option<&'static Voice> {
        let p = self.prefs.lock().unwrap();
        let id = match kind {
            Kind::Listen => p.listen.clone(),
            Kind::Speak => p.speak.clone(),
        }?;
        find(&id).ok().filter(|v| self.present(v))
    }

    /// What an engine needs to load `v`: its family, a path for each role and
    /// the speech detector's model for a listening voice.
    pub fn config(&self, v: &Voice) -> Value {
        let dir = self.store.join(v.id);
        let mut c = json!({ "id": v.id, "engine": v.engine, "speaker": v.speaker });
        for (role, name) in v.roles {
            let p = if name.starts_with('.') {
                // A Piper voice's model is the one .onnx file.
                v.files
                    .iter()
                    .find(|f| f.keep.ends_with(name) && !f.keep.contains('/'))
                    .map(|f| dir.join(f.keep))
                    .unwrap_or_default()
            } else {
                dir.join(name)
            };
            c[*role] = p.display().to_string().into();
        }
        if v.kind == Kind::Listen {
            c["vad"] = self.path(v, &VAD).display().to_string().into();
        }
        c
    }

    /// The chosen voices, as the engines load them; null for the system's.
    pub fn engine(&self) -> Value {
        let of = |k| self.chosen(k).map_or(Value::Null, |v| self.config(v));
        json!({ "listen": of(Kind::Listen), "speak": of(Kind::Speak) })
    }

    pub fn choose(&self, kind: Kind, id: Option<&str>) -> Res<()> {
        if let Some(id) = id {
            let v = find(id)?;
            if v.kind != kind {
                return Err(format!("{} cannot {}.", v.name, kind.verb()));
            }
            if !self.present(v) {
                return Err(format!("Download {} first.", v.name));
            }
        }
        let mut p = self.prefs.lock().unwrap().clone();
        let id = id.map(String::from);
        match kind {
            Kind::Listen => p.listen = id,
            Kind::Speak => p.speak = id,
        }
        if let Some(dir) = self.prefs_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let body = serde_json::to_vec_pretty(&p).map_err(|e| e.to_string())?;
        std::fs::write(&self.prefs_path, body)
            .map_err(|e| format!("cannot save the voice settings: {e}"))?;
        *self.prefs.lock().unwrap() = p;
        self.tell();
        Ok(())
    }

    pub fn view(&self) -> Value {
        let downloading = self.download.lock().unwrap().as_ref().map(|d| d.0.clone());
        let p = self.prefs.lock().unwrap().clone();
        let voices: Vec<Value> = CATALOG
            .iter()
            .map(|v| {
                let chosen = match v.kind {
                    Kind::Listen => p.listen.as_deref(),
                    Kind::Speak => p.speak.as_deref(),
                } == Some(v.id);
                json!({
                    "id": v.id, "name": v.name, "kind": v.kind, "langs": v.langs,
                    "about": v.about, "license": v.license, "bytes": v.bytes(),
                    "have": self.have(v), "present": self.present(v),
                    "chosen": chosen && self.present(v),
                    "sample": self.has_sample(v),
                    "downloading": downloading.as_deref() == Some(v.id),
                })
            })
            .collect();
        json!({ "voices": voices, "free": free_space(&self.store) })
    }

    /// Whether [`Inner::sample`] has something to play for `v`.
    fn has_sample(&self, v: &Voice) -> bool {
        v.sample.is_some() || (cfg!(desktop) && v.kind == Kind::Speak && self.present(v))
    }

    /// What `v` sounds like, as an audio file: its recording, fetched once
    /// and checked like the voice's files, or, on a computer and once
    /// downloaded, a phrase it reads now.
    pub async fn sample(&self, v: &'static Voice) -> Res<Vec<u8>> {
        if let Some(f) = v.sample {
            let dst = self.store.join("samples").join(format!("{}.mp3", v.id));
            if !std::fs::metadata(&dst).is_ok_and(|m| m.len() == f.bytes) {
                if let Some(dir) = dst.parent() {
                    tokio::fs::create_dir_all(dir)
                        .await
                        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
                }
                let url = crate::gguf_hub::file_url(f.repo, f.revision, f.path);
                let quiet = Channel::new(|_| Ok(()));
                let cancel = AtomicBool::new(false);
                fetch_file(
                    &self.http, &url, &dst, f.bytes, f.sha256, None, &cancel, &quiet,
                )
                .await?;
            }
            return tokio::fs::read(&dst)
                .await
                .map_err(|e| format!("cannot read {}: {e}", dst.display()));
        }
        #[cfg(desktop)]
        if v.kind == Kind::Speak && self.present(v) {
            let c = self.config(v);
            let text = if v.langs.contains("Russian") {
                "Привет! Я Тачи. Так я буду читать тебе ответы."
            } else {
                "Hi, I am Tachy. This is how I will read my answers to you."
            };
            return tokio::task::spawn_blocking(move || {
                let (pcm, rate) = crate::voice_engine::mouth(&c)?.speak(text)?;
                Ok(crate::voice_engine::wav(&pcm, rate))
            })
            .await
            .map_err(|e| e.to_string())?;
        }
        Err(format!(
            "{} has no recording; download it to hear it.",
            v.name
        ))
    }

    /// Downloads `v`, resuming a broken download, and chooses it when
    /// nothing of its kind was chosen. One voice downloads at a time.
    pub async fn download(&self, v: &'static Voice, on: &Channel<Progress>) -> Res<()> {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut d = self.download.lock().unwrap();
            if let Some((other, _)) = d.as_ref() {
                return Err(if other == v.id {
                    "The voice is already downloading.".into()
                } else {
                    "Another voice is downloading; pause it first.".into()
                });
            }
            *d = Some((v.id.to_string(), cancel.clone()));
        }
        let out = self.fetch(v, &cancel, on).await;
        *self.download.lock().unwrap() = None;
        out?;
        if self.chosen(v.kind).is_none() {
            self.choose(v.kind, Some(v.id))?;
        }
        Ok(())
    }

    async fn fetch(&self, v: &Voice, cancel: &AtomicBool, on: &Channel<Progress>) -> Res<()> {
        let total = v.bytes();
        let need = total.saturating_sub(self.have(v)) + (64 << 20);
        if let Some(free) = free_space(&self.store)
            && free < need
        {
            return Err(format!(
                "{:.1} GB free; the voice needs {:.1} GB.",
                free as f64 / 1e9,
                need as f64 / 1e9
            ));
        }
        let mut done = 0;
        for f in v.all_files() {
            let dst = self.path(v, f);
            if !std::fs::metadata(&dst).is_ok_and(|m| m.len() == f.bytes) {
                if let Some(dir) = dst.parent() {
                    tokio::fs::create_dir_all(dir)
                        .await
                        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
                }
                let url = crate::gguf_hub::file_url(f.repo, f.revision, f.path);
                let report = Some((v.id, done, total));
                fetch_file(
                    &self.http, &url, &dst, f.bytes, f.sha256, report, cancel, on,
                )
                .await?;
            }
            done += f.bytes;
        }
        Ok(())
    }

    fn delete(&self, v: &Voice) -> Res<()> {
        if self
            .download
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|d| d.0 == v.id)
        {
            return Err("Pause the download first.".into());
        }
        let _ = std::fs::remove_dir_all(self.store.join(v.id));
        // The speech detector goes with the last listening voice.
        if v.kind == Kind::Listen
            && !CATALOG
                .iter()
                .any(|o| o.kind == Kind::Listen && o.id != v.id && self.present(o))
        {
            let _ = std::fs::remove_dir_all(self.store.join(VAD_DIR));
        }
        let mut p = self.prefs.lock().unwrap().clone();
        let was = |c: &Option<String>| c.as_deref() == Some(v.id);
        if was(&p.listen) || was(&p.speak) {
            if was(&p.listen) {
                p.listen = None;
            }
            if was(&p.speak) {
                p.speak = None;
            }
            let _ = std::fs::write(
                &self.prefs_path,
                serde_json::to_vec_pretty(&p).unwrap_or_default(),
            );
            *self.prefs.lock().unwrap() = p;
        }
        self.tell();
        Ok(())
    }
}

impl Kind {
    fn verb(self) -> &'static str {
        match self {
            Kind::Listen => "listen",
            Kind::Speak => "speak",
        }
    }
}

#[tauri::command]
pub async fn voice_state(voices: State<'_, Voices>) -> Res<Value> {
    Ok(voices.view())
}

/// Downloads voice `id`, resuming a broken download, and chooses it when
/// nothing of its kind was chosen. One voice downloads at a time.
#[tauri::command]
pub async fn voice_download(
    voices: State<'_, Voices>,
    id: String,
    on_event: Channel<Progress>,
) -> Res<()> {
    voices.download(find(&id)?, &on_event).await
}

/// A voice's sound as an audio file's bytes: the Listen buttons.
#[tauri::command]
pub async fn voice_sample(voices: State<'_, Voices>, id: String) -> Res<tauri::ipc::Response> {
    let bytes = voices.sample(find(&id)?).await?;
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
pub async fn voice_cancel(voices: State<'_, Voices>) -> Res<()> {
    if let Some((_, c)) = voices.download.lock().unwrap().as_ref() {
        c.store(true, Ordering::Relaxed);
    }
    Ok(())
}

#[tauri::command]
pub async fn voice_delete(voices: State<'_, Voices>, id: String) -> Res<()> {
    voices.delete(find(&id)?)
}

/// Chooses voice `id` for `kind`; no id goes back to the system's.
#[tauri::command]
pub async fn voice_use(voices: State<'_, Voices>, kind: Kind, id: Option<String>) -> Res<()> {
    voices.choose(kind, id.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tachyon-voice-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn put(voices: &Voices, v: &Voice) {
        for f in v.all_files() {
            let p = voices.path(v, f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::File::create(&p).unwrap().set_len(f.bytes).unwrap();
        }
    }

    #[test]
    fn the_catalog_is_pinned_and_each_role_names_a_file() {
        let mut ids = std::collections::HashSet::new();
        for v in CATALOG {
            assert!(ids.insert(v.id), "{} twice", v.id);
            for f in v.all_files() {
                assert_eq!(f.revision.len(), 40, "{} {}", v.id, f.path);
                assert_eq!(f.sha256.len(), 64, "{} {}", v.id, f.path);
                assert!(f.bytes > 0);
            }
            for (role, name) in v.roles {
                let named = name.starts_with('.')
                    || v.files
                        .iter()
                        .any(|f| f.keep == *name || f.keep.starts_with(&format!("{name}/")));
                assert!(named, "{} {role}", v.id);
            }
        }
        assert!(CATALOG.iter().any(|v| v.kind == Kind::Listen));
        assert!(CATALOG.iter().any(|v| v.kind == Kind::Speak));
    }

    #[test]
    fn a_speaking_voice_can_be_heard_before_it_is_downloaded_if_it_has_a_recording() {
        let voices = Voices::new(scratch("sample"), &scratch("sample-config"));
        let has = |id: &str| voices.has_sample(find(id).unwrap());
        assert!(has("piper-ru-dmitri") && has("piper-ru-denis"));
        assert!(!has("gigaam-v4") && !has("kokoro-en"));
        for v in CATALOG {
            if let Some(f) = v.sample {
                assert_eq!(v.kind, Kind::Speak, "{}", v.id);
                assert_eq!((f.revision.len(), f.sha256.len()), (40, 64), "{}", v.id);
            }
        }
        // Downloaded, a voice reads a phrase on a computer, which has the engine.
        let kokoro = find("kokoro-en").unwrap();
        put(&voices, kokoro);
        assert_eq!(voices.has_sample(kokoro), cfg!(desktop));
    }

    #[test]
    fn a_voice_is_chosen_only_when_complete_and_its_config_points_at_its_files() {
        let dir = scratch("choose");
        let voices = Voices::new(dir.join("store"), &dir.join("config"));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        voices.on_change(move |e| s.lock().unwrap().push(e));
        let giga = find("gigaam-v4").unwrap();
        assert_eq!(
            voices.choose(Kind::Listen, Some("gigaam-v4")).unwrap_err(),
            "Download GigaAM v4 first."
        );
        assert!(voices.choose(Kind::Speak, Some("gigaam-v4")).is_err());
        put(&voices, giga);
        voices.choose(Kind::Listen, Some("gigaam-v4")).unwrap();
        let e = voices.engine();
        assert_eq!(e["speak"], Value::Null);
        assert_eq!(e["listen"]["engine"], "transducer");
        for role in ["encoder", "decoder", "joiner", "tokens", "vad"] {
            let p = e["listen"][role].as_str().unwrap();
            assert!(Path::new(p).exists(), "{role} {p}");
        }
        let dmitri = find("piper-ru-dmitri").unwrap();
        put(&voices, dmitri);
        voices.choose(Kind::Speak, Some(dmitri.id)).unwrap();
        let c = voices.config(dmitri);
        assert!(
            c["model"]
                .as_str()
                .unwrap()
                .ends_with("ru_RU-dmitri-medium.onnx")
        );
        assert!(Path::new(c["dataDir"].as_str().unwrap()).is_dir());
        // The choice survives a restart.
        let again = Voices::new(dir.join("store"), &dir.join("config"));
        assert_eq!(again.engine()["speak"]["id"], "piper-ru-dmitri");
        // Deleting the chosen voice goes back to the system's, and the speech
        // detector leaves with the last listening voice.
        voices.delete(giga).unwrap();
        assert_eq!(voices.engine()["listen"], Value::Null);
        assert!(!dir.join("store").join(VAD_DIR).exists());
        let last = seen.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last["speak"]["id"], "piper-ru-dmitri");
        assert_eq!(last["listen"], Value::Null);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
