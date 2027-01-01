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
    /// TRELLIS.2 on our own worker (`workers/trellis`): image to 3D.
    Trellis,
    /// Our own image generator (`workers/image`): words to a picture.
    Image,
}

impl Provider {
    /// Every provider, in a stable order.
    pub const ALL: [Provider; 11] = [
        Provider::Worldlabs,
        Provider::World,
        Provider::Meshy,
        Provider::Tripo,
        Provider::Rodin,
        Provider::Elevenlabs,
        Provider::Openai,
        Provider::Fal,
        Provider::Stability,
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
                KeyStatus {
                    provider: p,
                    env_var: p.env_var(),
                    source,
                    masked,
                    shadowed_file_key: env.is_some() && file_key.is_some(),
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
    fn parse_errors_list_providers() {
        assert_eq!(Provider::parse("Meshy").unwrap(), Provider::Meshy);
        assert_eq!(Provider::parse("trellis").unwrap().env_var(), "VELAY_TRELLIS_KEY");
        let e = Provider::parse("nope").unwrap_err().to_string();
        assert!(e.contains("worldlabs") && e.contains("elevenlabs"), "{e}");
    }
}
