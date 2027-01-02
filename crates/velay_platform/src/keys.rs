//! Generation-provider API keys.
//!
//! A key comes from the provider's env var (it wins, so CI and shells can override) or from
//! `<velay home>/keys.json`, which is written with mode 0600 and tightened back to 0600 if it is
//! found readable by others. Keys are held in [`Secret`], whose `Debug` and `Display` print only
//! the masked form (`sk-…abcd`), so a key can't end up in a log line or a method result by
//! accident. The only way to the raw text is [`Secret::expose`], used at the provider call.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The generation providers Velay knows how to route to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// World Labs Marble: Gaussian-splat worlds with a collider.
    Worldlabs,
    /// Our own world generator (`workers/world`): words or a picture to a splat world.
    World,
    /// Meshy: text/image to 3D, texturing, rigging.
    Meshy,
    /// Tripo: text/image to 3D.
    Tripo,
    /// Hyper3D Rodin: high-detail image to 3D.
    Rodin,
    /// ElevenLabs: sound effects, voice, music.
    Elevenlabs,
    /// OpenAI: image and texture generation.
    Openai,
    /// fal.ai: hosted image/texture models.
    Fal,
    /// Stability AI: image and texture generation.
    Stability,
    /// Google Gemini (Nano Banana): words, and reference pictures, to a picture.
    Google,
    /// TRELLIS.2 on our own worker (`workers/trellis`): image to 3D.
    Trellis,
    /// Our own image generator (`workers/image`): words to a picture.
    Image,
}

impl Provider {
    /// Every provider, in a stable order.
    pub const ALL: [Provider; 12] = [
        Provider::Worldlabs,
        Provider::World,
        Provider::Meshy,
        Provider::Tripo,
        Provider::Rodin,
        Provider::Elevenlabs,
        Provider::Openai,
        Provider::Fal,
        Provider::Stability,
        Provider::Google,
        Provider::Trellis,
        Provider::Image,
    ];

    /// The lowercase id used in `keys.json`, prices and method params.
    pub fn id(self) -> &'static str {
        match self {
            Provider::Worldlabs => "worldlabs",
            Provider::World => "world",
            Provider::Meshy => "meshy",
            Provider::Tripo => "tripo",
            Provider::Rodin => "rodin",
            Provider::Elevenlabs => "elevenlabs",
            Provider::Openai => "openai",
            Provider::Fal => "fal",
            Provider::Stability => "stability",
            Provider::Google => "google",
            Provider::Trellis => "trellis",
            Provider::Image => "image",
        }
    }

    /// The env var holding the key.
    pub fn env_var(self) -> &'static str {
        match self {
            Provider::Worldlabs => "WORLDLABS_API_KEY",
            Provider::World => "VELAY_WORLD_KEY",
            Provider::Meshy => "MESHY_API_KEY",
            Provider::Tripo => "TRIPO_API_KEY",
            Provider::Rodin => "RODIN_API_KEY",
            Provider::Elevenlabs => "ELEVENLABS_API_KEY",
            Provider::Openai => "OPENAI_API_KEY",
            Provider::Fal => "FAL_KEY",
            Provider::Stability => "STABILITY_API_KEY",
            Provider::Google => "GEMINI_API_KEY",
            Provider::Trellis => "VELAY_TRELLIS_KEY",
            Provider::Image => "VELAY_IMAGE_KEY",
        }
    }

    /// Where a person gets a key.
    pub fn signup_url(self) -> &'static str {
        match self {
            Provider::Worldlabs => "https://platform.worldlabs.ai",
            Provider::World => "https://github.com/edsonayllon/velayengine/blob/main/workers/world/modal_app.py",
            Provider::Meshy => "https://www.meshy.ai/api",
            Provider::Tripo => "https://platform.tripo3d.ai",
            Provider::Rodin => "https://hyper3d.ai/api",
            Provider::Elevenlabs => "https://elevenlabs.io/app/settings/api-keys",
            Provider::Openai => "https://platform.openai.com/api-keys",
            Provider::Fal => "https://fal.ai/dashboard/keys",
            Provider::Stability => "https://platform.stability.ai/account/keys",
            Provider::Google => "https://aistudio.google.com/apikey",
            Provider::Trellis => "https://github.com/edsonayllon/velayengine/blob/main/workers/trellis/modal_app.py",
            Provider::Image => "https://github.com/edsonayllon/velayengine/blob/main/workers/image/modal_app.py",
        }
    }

    /// Parses a provider id (case-insensitive), with an error that lists the valid ones.
    pub fn parse(s: &str) -> Result<Provider> {
        let lower = s.trim().to_ascii_lowercase();
        Provider::ALL.into_iter().find(|p| p.id() == lower).with_context(|| {
            let ids: Vec<&str> = Provider::ALL.iter().map(|p| p.id()).collect();
            format!("unknown provider {s:?}; known providers: {}", ids.join(", "))
        })
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// An API key. Prints masked; [`Secret::expose`] is the only way to the raw text.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Secret {
        Secret(s.into())
    }

    /// The raw key, for the provider request header and nothing else.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// `sk-…abcd`: the key's prefix up to its first `-`/`_` (if short) and its last 4 characters.
    /// Keys under 12 characters show only `…` and their last 2, so little of a short key leaks.
    pub fn masked(&self) -> String {
        let chars: Vec<char> = self.0.chars().collect();
        if chars.len() < 12 {
            let tail: String = chars[chars.len().saturating_sub(2)..].iter().collect();
            return format!("…{tail}");
        }
        let prefix: String = match chars.iter().take(6).position(|c| *c == '-' || *c == '_') {
            Some(i) => chars[..=i].iter().collect(),
            None => String::new(),
        };
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{prefix}…{tail}")
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Secret({})", self.masked())
    }
}

impl fmt::Display for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.masked())
    }
}

/// Where a key was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KeySource {
    Env,
    File,
}

/// One provider's key status, safe to show anyone.
#[derive(Clone, Debug, Serialize)]
pub struct KeyStatus {
    pub provider: Provider,
    pub env_var: &'static str,
    /// `env`, `file`, or `null` when there is no key.
    pub source: Option<KeySource>,
    /// The masked key, e.g. `sk-…abcd`.
    pub masked: Option<String>,
    /// Set when both the env var and keys.json have a key: the env var is the one used.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub shadowed_file_key: bool,
    /// The provider whose key is sent instead when this one has none: our workers usually share one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uses_key_of: Option<Provider>,
    pub signup_url: &'static str,
}

#[derive(Default, Serialize, Deserialize)]
struct KeysFile {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    keys: BTreeMap<String, String>,
}

type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Provider keys from env vars and `keys.json`. Reads the file on every lookup, so a key set
/// from the CLI is seen by a running server without a restart.
#[derive(Clone)]
pub struct KeyStore {
    home: PathBuf,
    env: EnvLookup,
}

impl KeyStore {
    /// Keys from the process environment and `<home>/keys.json`.
    pub fn open(home: &Path) -> KeyStore {
        KeyStore::with_env(home, |name| std::env::var(name).ok())
    }

    /// Keys from a custom environment (tests use this to stay hermetic).
    pub fn with_env(home: &Path, env: impl Fn(&str) -> Option<String> + Send + Sync + 'static) -> KeyStore {
        KeyStore { home: home.to_path_buf(), env: Arc::new(env) }
    }

    /// `<home>/keys.json`.
    pub fn path(&self) -> PathBuf {
        self.home.join("keys.json")
    }

    fn env_key(&self, p: Provider) -> Option<Secret> {
        (self.env)(p.env_var()).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).map(Secret)
    }

    fn read_file(&self) -> Result<KeysFile> {
        let path = self.path();
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(KeysFile::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        enforce_private(&path);
        // Never include the file's text in the error: it holds keys.
        serde_json::from_str(&text)
            .map_err(|e| anyhow::anyhow!("{} is not valid JSON (line {}); fix or delete it", path.display(), e.line()))
    }

    /// The key to use for `p`, and where it came from. The env var wins over keys.json.
    pub fn get(&self, p: Provider) -> Result<Option<(Secret, KeySource)>> {
        if let Some(k) = self.env_key(p) {
            return Ok(Some((k, KeySource::Env)));
        }
        let file = self.read_file()?;
        Ok(file.keys.get(p.id()).filter(|k| !k.is_empty()).map(|k| (Secret(k.clone()), KeySource::File)))
    }

    /// Every provider's status, masked.
    pub fn status(&self) -> Result<Vec<KeyStatus>> {
        let file = self.read_file()?;
        // As the forge picks it: the local demo's key is a Hugging Face token, which no worker of ours gets.
        let shared = [self.env_key(Provider::Trellis), file.keys.get("trellis").map(|k| Secret(k.clone()))]
            .into_iter()
            .flatten()
            .any(|k| !k.0.is_empty() && !k.0.starts_with("hf_"));
        Ok(Provider::ALL
            .into_iter()
            .map(|p| {
                let env = self.env_key(p);
                let file_key = file.keys.get(p.id()).filter(|k| !k.is_empty()).map(|k| Secret(k.clone()));
                let (source, masked) = match (&env, &file_key) {
                    (Some(k), _) => (Some(KeySource::Env), Some(k.masked())),
                    (None, Some(k)) => (Some(KeySource::File), Some(k.masked())),
                    (None, None) => (None, None),
                };
                let borrows = source.is_none() && shared && matches!(p, Provider::World | Provider::Image);
                KeyStatus {
                    provider: p,
                    env_var: p.env_var(),
                    source,
                    masked,
                    shadowed_file_key: env.is_some() && file_key.is_some(),
                    uses_key_of: borrows.then_some(Provider::Trellis),
                    signup_url: p.signup_url(),
                }
            })
            .collect())
    }

    /// Stores `key` for `p` in keys.json (mode 0600). Returns the masked key.
    pub fn set(&self, p: Provider, key: &str) -> Result<String> {
        let key = key.trim();
        if key.len() < 8 {
            bail!("that {p} key is too short to be real ({} characters); paste the whole key", key.len());
        }
        if key.len() > 1024 || key.chars().any(|c| c.is_whitespace() || c.is_control()) {
            bail!("that {p} key contains whitespace or is over 1024 characters; paste only the key");
        }
        let mut file = self.read_file()?;
        file.version = 1;
        file.keys.insert(p.id().to_string(), key.to_string());
        self.write_file(&file)?;
        Ok(Secret(key.to_string()).masked())
    }

    /// Removes `p`'s key from keys.json. Returns whether there was one. (An env var key can only
    /// be removed from the environment.)
    pub fn remove(&self, p: Provider) -> Result<bool> {
        let mut file = self.read_file()?;
        let had = file.keys.remove(p.id()).is_some();
        if had {
            file.version = 1;
            self.write_file(&file)?;
        }
        Ok(had)
    }

    /// Whether `p` still has a key from its env var.
    pub fn has_env_key(&self, p: Provider) -> bool {
        self.env_key(p).is_some()
    }

    fn write_file(&self, file: &KeysFile) -> Result<()> {
        make_private_dir(&self.home)?;
        crate::write_private(&self.path(), &serde_json::to_string_pretty(file)?, 0o600)
    }
}

/// Where one of our own workers' addresses was found. The address is never shown: anyone who has it
/// can wake the GPU, and agents write into repositories that may be public.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkerStatus {
    pub worker: Provider,
    pub env_var: String,
    /// `env`, `file`, or `null` when there is no address.
    pub source: Option<KeySource>,
}

/// The providers that run on a GPU the person rents, so each has an address of its own.
pub const WORKERS: [Provider; 3] = [Provider::World, Provider::Trellis, Provider::Image];

/// The env var holding a worker's address.
fn url_var(p: Provider) -> String {
    format!("VELAY_{}_URL", p.id().to_uppercase())
}

impl KeyStore {
    /// `<home>/workers.json`: `{"image": "https://..."}`. Beside keys.json rather than in it, so an
    /// older Velay that rewrites the keys keeps the addresses.
    pub fn workers_path(&self) -> PathBuf {
        self.home.join("workers.json")
    }

    fn read_workers(&self) -> Result<BTreeMap<String, String>> {
        let path = self.workers_path();
        match std::fs::read_to_string(&path) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| {
                anyhow::anyhow!("{} is not valid JSON (line {}); fix or delete it", path.display(), e.line())
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// The env var `p`'s address comes from, when it is set: it wins over the saved one.
    pub fn env_url_var(&self, p: Provider) -> Option<String> {
        let var = url_var(p);
        (self.env)(&var).is_some_and(|u| !u.trim().is_empty()).then_some(var)
    }

    /// Each worker of ours, and where its address comes from.
    pub fn workers(&self) -> Result<Vec<WorkerStatus>> {
        let saved = self.read_workers()?;
        Ok(WORKERS
            .into_iter()
            .map(|worker| WorkerStatus {
                worker,
                env_var: url_var(worker),
                source: if self.env_url_var(worker).is_some() {
                    Some(KeySource::Env)
                } else {
                    saved.get(worker.id()).filter(|u| !u.trim().is_empty()).map(|_| KeySource::File)
                },
            })
            .collect())
    }

    /// Saves a worker's address in workers.json (mode 0600), or forgets it when `url` is empty.
    pub fn set_worker(&self, p: Provider, url: &str) -> Result<()> {
        if !WORKERS.contains(&p) {
            bail!("{p} isn't a worker of ours; the workers are world, trellis and image");
        }
        let url = url.trim().trim_end_matches('/');
        let mut saved = self.read_workers()?;
        if url.is_empty() {
            saved.remove(p.id());
        } else {
            check_worker_url(url)?;
            saved.insert(p.id().to_string(), url.to_string());
        }
        make_private_dir(&self.home)?;
        crate::write_private(&self.workers_path(), &serde_json::to_string_pretty(&saved)?, 0o600)
    }
}

/// The worker's key goes to this address, so it must be https unless it is this machine.
fn check_worker_url(url: &str) -> Result<()> {
    let plain = url.chars().all(|c| c.is_ascii_graphic()) && !url.contains(['@', '?', '#', '\\']);
    let host = |rest: &str| rest.split('/').next().unwrap_or("").to_string();
    let ok = match url.split_once("://") {
        Some(("https", rest)) => !host(rest).is_empty(),
        Some(("http", rest)) => {
            let host = host(rest);
            let name = host.rsplit_once(':').filter(|(_, port)| port.parse::<u16>().is_ok()).map_or(&*host, |(n, _)| n);
            matches!(name, "localhost" | "127.0.0.1" | "[::1]")
        }
        _ => false,
    };
    if !plain || !ok {
        bail!("a worker's address looks like https://...modal.run (http only for this machine)");
    }
    Ok(())
}

/// Creates the Velay home with mode 0700 if it doesn't exist yet.
pub(crate) fn make_private_dir(dir: &Path) -> Result<()> {
    if dir.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Tightens a secrets file back to 0600 if group or others can read it.
fn enforce_private(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = std::fs::metadata(path)
            && m.permissions().mode() & 0o077 != 0
        {
            log::warn!("{} was readable by other users; restricting it to 0600", path.display());
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(tag: &str, env: &[(&'static str, &'static str)]) -> KeyStore {
        let env: BTreeMap<&str, &str> = env.iter().copied().collect();
        KeyStore::with_env(&crate::test_home(tag), move |n| env.get(n).map(|v| v.to_string()))
    }

    #[test]
    fn masks_keys() {
        assert_eq!(Secret::new("sk-proj-1234567890abcd").masked(), "sk-…abcd");
        assert_eq!(Secret::new("abcdefghijklmnop").masked(), "…mnop");
        assert_eq!(Secret::new("short123").masked(), "…23");
        assert_eq!(format!("{:?}", Secret::new("sk-secretsecretWXYZ")), "Secret(sk-…WXYZ)");
        assert!(!format!("{}", Secret::new("sk-secretsecretWXYZ")).contains("secret"));
    }

    #[test]
    fn set_get_remove_with_private_perms() {
        let s = store("keys", &[]);
        assert!(s.get(Provider::Meshy).unwrap().is_none());
        assert_eq!(s.set(Provider::Meshy, "  msy_0123456789abcdef  ").unwrap(), "msy_…cdef");
        let (k, src) = s.get(Provider::Meshy).unwrap().unwrap();
        assert_eq!((k.expose(), src), ("msy_0123456789abcdef", KeySource::File));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(s.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let status = serde_json::to_string(&s.status().unwrap()).unwrap();
        assert!(!status.contains("0123456789"), "status leaked a key: {status}");
        assert!(s.remove(Provider::Meshy).unwrap());
        assert!(!s.remove(Provider::Meshy).unwrap());
        assert!(s.get(Provider::Meshy).unwrap().is_none());
        assert!(s.set(Provider::Meshy, "short").is_err());
        assert!(s.set(Provider::Meshy, "has a space in it").is_err());
    }

    #[test]
    fn env_wins_and_loose_perms_are_tightened() {
        let s = store("env", &[("ELEVENLABS_API_KEY", "el-envkey0000001111")]);
        s.set(Provider::Elevenlabs, "el-filekey000002222").unwrap();
        let (k, src) = s.get(Provider::Elevenlabs).unwrap().unwrap();
        assert_eq!((k.expose(), src), ("el-envkey0000001111", KeySource::Env));
        let st = s.status().unwrap().into_iter().find(|x| x.provider == Provider::Elevenlabs).unwrap();
        assert!(st.shadowed_file_key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(s.path(), std::fs::Permissions::from_mode(0o644)).unwrap();
            s.status().unwrap();
            let mode = std::fs::metadata(s.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn worker_addresses_are_saved_and_checked() {
        let s = store("workers", &[("VELAY_WORLD_URL", "https://world")]);
        let from = |s: &KeyStore, p| s.workers().unwrap().into_iter().find(|w| w.worker == p).unwrap().source;
        assert_eq!(from(&s, Provider::Image), None);
        assert_eq!(from(&s, Provider::World), Some(KeySource::Env));
        s.set_worker(Provider::Image, " https://me--image.modal.run/ ").unwrap();
        s.set_worker(Provider::Trellis, "http://localhost:8765").unwrap();
        assert_eq!(from(&s, Provider::Image), Some(KeySource::File));
        let text = std::fs::read_to_string(s.workers_path()).unwrap();
        assert!(text.contains("\"https://me--image.modal.run\""), "{text}");
        for bad in [
            "http://me.modal.run",
            "http://localhost.evil.com",
            "http://localhost@evil.com",
            "me.modal.run",
            "https://",
        ] {
            assert!(s.set_worker(Provider::Image, bad).is_err(), "{bad}");
        }
        assert!(s.set_worker(Provider::Meshy, "https://x").is_err());
        s.set_worker(Provider::Image, "").unwrap();
        assert_eq!(from(&s, Provider::Image), None);
        assert_eq!(from(&s, Provider::Trellis), Some(KeySource::File), "the others stay");
    }

    #[test]
    fn status_says_when_the_object_workers_key_serves() {
        let s = store("shared", &[]);
        let image =
            |s: &KeyStore| s.status().unwrap().into_iter().find(|k| k.provider == Provider::Image).unwrap().uses_key_of;
        assert_eq!(image(&s), None);
        s.set(Provider::Trellis, "hf_0123456789").unwrap();
        assert_eq!(image(&s), None, "a Hugging Face token is never lent");
        s.set(Provider::Trellis, "worker-0123456789").unwrap();
        assert_eq!(image(&s), Some(Provider::Trellis));
        s.set(Provider::Image, "image-0123456789").unwrap();
        assert_eq!(image(&s), None);
    }

    #[test]
    fn parse_errors_list_providers() {
        assert_eq!(Provider::parse("Meshy").unwrap(), Provider::Meshy);
        assert_eq!(Provider::parse("google").unwrap().env_var(), "GEMINI_API_KEY");
        assert_eq!(Provider::parse("trellis").unwrap().env_var(), "VELAY_TRELLIS_KEY");
        let e = Provider::parse("nope").unwrap_err().to_string();
        assert!(e.contains("worldlabs") && e.contains("elevenlabs"), "{e}");
    }
}
