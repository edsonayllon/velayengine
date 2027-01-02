//! Generation providers behind one trait: text/image → mesh (Meshy, Tripo), text → splat world
//! (World Labs Marble), text → texture (Meshy), text → image (our own worker, Google Gemini),
//! text → sound effects, music and voice (ElevenLabs).
//!
//! Every provider call goes through [`Http`] (blocking `ureq` in production, a mock in tests)
//! and a [`Meter`] (the platform crate charges credits; the default is free). Keys come from
//! environment variables or `~/.velay/keys.json`. Long jobs return an id that
//! `forge.job_status` polls; results are downloaded into `assets/forge/` and cached by request
//! hash like every other forge output.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
#[cfg(feature = "providers")]
use std::time::Duration;

/// What kind of asset a request makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    TextToMesh,
    ImageToMesh,
    TextToWorld,
    TextToTexture,
    TextToImage,
    TextToSfx,
    TextToMusic,
    TextToVoice,
}

impl Kind {
    pub const ALL: [Kind; 8] = [
        Kind::TextToMesh,
        Kind::ImageToMesh,
        Kind::TextToWorld,
        Kind::TextToTexture,
        Kind::TextToImage,
        Kind::TextToSfx,
        Kind::TextToMusic,
        Kind::TextToVoice,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Kind::TextToMesh => "text_to_mesh",
            Kind::ImageToMesh => "image_to_mesh",
            Kind::TextToWorld => "text_to_world",
            Kind::TextToTexture => "text_to_texture",
            Kind::TextToImage => "text_to_image",
            Kind::TextToSfx => "text_to_sfx",
            Kind::TextToMusic => "text_to_music",
            Kind::TextToVoice => "text_to_voice",
        }
    }
}

/// A blocking HTTP response.
#[derive(Clone, Debug, Default)]
pub struct Response {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl Response {
    pub fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).with_context(|| {
            format!("expected JSON, got {:?}", String::from_utf8_lossy(&self.body[..self.body.len().min(200)]))
        })
    }
}

/// The network, as the forge sees it. Tests substitute a mock; nothing else touches sockets.
pub trait Http: Send {
    fn request(&self, method: &str, url: &str, headers: &[(String, String)], body: Option<&Value>) -> Result<Response>;
    /// Uploads raw bytes (a provider's presigned URL). The default refuses, for builds without a network.
    fn put(&self, url: &str, _headers: &[(String, String)], _body: &[u8]) -> Result<Response> {
        anyhow::bail!("this HTTP client cannot upload files (requested {url})")
    }
}

/// Blocking HTTP through `ureq`, with timeouts so a stalled provider fails instead of hanging.
#[cfg(feature = "providers")]
pub struct UreqHttp {
    agent: ureq::Agent,
}

#[cfg(feature = "providers")]
impl Default for UreqHttp {
    fn default() -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(120)))
            .http_status_as_error(false)
            .build();
        UreqHttp { agent: config.into() }
    }
}

#[cfg(feature = "providers")]
impl Http for UreqHttp {
    fn request(&self, method: &str, url: &str, headers: &[(String, String)], body: Option<&Value>) -> Result<Response> {
        let mut res = match method {
            "GET" => {
                let mut r = self.agent.get(url);
                for (k, v) in headers {
                    r = r.header(k.as_str(), v.as_str());
                }
                r.call()
            }
            _ => {
                let mut r = self.agent.post(url);
                for (k, v) in headers {
                    r = r.header(k.as_str(), v.as_str());
                }
                r.send_json(body.cloned().unwrap_or(Value::Null))
            }
        }
        .with_context(|| format!("{method} {url} failed"))?;
        let status = res.status().as_u16();
        let content_type = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let body = res.body_mut().with_config().limit(512 * 1024 * 1024).read_to_vec()?;
        Ok(Response { status, content_type, body })
    }

    fn put(&self, url: &str, headers: &[(String, String)], body: &[u8]) -> Result<Response> {
        let mut r = self.agent.put(url);
        for (k, v) in headers {
            r = r.header(k.as_str(), v.as_str());
        }
        let mut res = r.send(body).with_context(|| format!("PUT {url} failed"))?;
        let status = res.status().as_u16();
        let content_type = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let body = res.body_mut().read_to_vec()?;
        Ok(Response { status, content_type, body })
    }
}

/// No network: every request fails. Used when the forge is built without `providers` (players
/// on the web and mobile, which animate forged characters but never call providers).
pub struct NoHttp;

impl Http for NoHttp {
    fn request(&self, _: &str, url: &str, _: &[(String, String)], _: Option<&Value>) -> Result<Response> {
        anyhow::bail!("this build has no network access for generation providers (requested {url})")
    }
}

/// Credit metering. The platform crate implements this to charge users; `authorize` runs
/// before a request is sent (and can refuse it), `record` after it succeeds.
pub trait Meter: Send {
    fn authorize(&self, provider: &str, kind: Kind) -> Result<()>;
    fn record(&self, provider: &str, kind: Kind, job: &str);
}

/// No metering: bring-your-own-key use is free.
pub struct FreeMeter;

impl Meter for FreeMeter {
    fn authorize(&self, _: &str, _: Kind) -> Result<()> {
        Ok(())
    }
    fn record(&self, _: &str, _: Kind, _: &str) {}
}

/// A file in the Velay home: `$VELAY_HOME`, else `~/.velay`. The platform crate writes them.
fn home_file(name: &str) -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("VELAY_HOME").filter(|h| !h.is_empty()) {
        return Some(PathBuf::from(h).join(name));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".velay").join(name))
}

/// Where API keys come from: explicit overrides, then environment variables, then
/// `keys.json` in the Velay home (see [`Keys::get`]), as written by `platform.set_key`.
#[derive(Clone, Debug, Default)]
pub struct Keys {
    pub overrides: BTreeMap<String, String>,
    /// Read the process environment and the keys file (off in tests).
    pub system: bool,
}

impl Keys {
    pub fn system() -> Keys {
        Keys { overrides: BTreeMap::new(), system: true }
    }

    pub fn get(&self, provider: &str, env: &str) -> Option<String> {
        if let Some(k) = self.overrides.get(provider) {
            return Some(k.clone());
        }
        if !self.system {
            return None;
        }
        let file = home_file("keys.json")
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        Self::find(provider, env, |name| std::env::var(name).ok(), &file, is_loopback(&trellis_base()))
    }

    /// The key for `provider` from the environment, then from the parsed keys file.
    /// `local_worker` is whether the TRELLIS worker runs on this machine.
    fn find(
        provider: &str,
        env: &str,
        vars: impl Fn(&str) -> Option<String>,
        file: &Value,
        local_worker: bool,
    ) -> Option<String> {
        // The platform writes `{"version": 1, "keys": {"meshy": "..."}}`; a flat map also works.
        let keys = file.get("keys").filter(|k| k.is_object()).unwrap_or(file);
        let var = |name: &str| vars(name).filter(|k| !k.is_empty());
        let stored = |name: &str| keys.get(name).and_then(Value::as_str).filter(|k| !k.is_empty()).map(str::to_string);
        let own = || stored(provider).or_else(|| stored(env));
        var(env).or_else(|| match provider {
            // The platform calls World Labs "worldlabs"; the forge's adapter is "marble".
            "marble" => stored("marble").or_else(|| stored("worldlabs")).or_else(|| stored(env)),
            // Our workers usually share one key, so the object worker's serves for the world worker too.
            // The local demo's key is a Hugging Face token, which no worker elsewhere should see.
            "world" => {
                let ours = |k: &String| !k.starts_with("hf_");
                own()
                    .filter(ours)
                    .or_else(|| var("VELAY_TRELLIS_KEY").filter(ours))
                    .or_else(|| stored("trellis").filter(ours))
            }
            // A worker on this machine is usually the Hugging Face demo's, which passes the key on
            // as the token: so the token goes first, and a rented worker's stored key isn't sent
            // to Hugging Face. A worker elsewhere is never sent the person's token.
            "trellis" if local_worker => {
                var("HF_TOKEN").or_else(|| stored("huggingface")).or_else(|| stored("HF_TOKEN")).or_else(own)
            }
            // Our workers usually share one key, so the object worker's serves for the image worker too.
            // The local demo's key is a Hugging Face token, which no worker elsewhere should see.
            "image" => {
                let ours = |k: &String| !k.starts_with("hf_");
                own().or_else(|| var("VELAY_TRELLIS_KEY").filter(ours)).or_else(|| stored("trellis").filter(ours))
            }
            _ => own(),
        })
    }
}

/// The address of one of our workers (`world`, `trellis` or `image`): its `VELAY_<WORKER>_URL`, else
/// the one `platform.set_worker` saved in `workers.json`, else empty. The file serves a hub or a
/// server whose shell never had the variable. Read on every use, so a running engine sees a change.
fn worker_url(worker: &str) -> String {
    // Unit tests never depend on what this machine has saved.
    let file = if cfg!(test) { None } else { home_file("workers.json") };
    let saved = file
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    find_worker_url(worker, |name| std::env::var(name).ok(), &saved)
}

fn find_worker_url(worker: &str, vars: impl Fn(&str) -> Option<String>, saved: &Value) -> String {
    let url = vars(&format!("VELAY_{}_URL", worker.to_uppercase())).filter(|u| !u.trim().is_empty());
    let url = url.or_else(|| saved.get(worker).and_then(Value::as_str).map(str::to_string)).unwrap_or_default();
    url.trim().trim_end_matches('/').to_string()
}

/// The TRELLIS worker's address, or the local demo worker when none is set.
fn trellis_base() -> String {
    Some(worker_url("trellis")).filter(|u| !u.is_empty()).unwrap_or_else(|| "http://127.0.0.1:8765".into())
}

/// What to say when a worker has no address. It may well be deployed, so that comes first.
fn no_address(worker: &str) -> String {
    format!(
        "the {worker} worker's address isn't set here (the worker itself may be fine): call platform_set_worker \
         {{worker: \"{worker}\", url}} with the address the person gives you, or set VELAY_{}_URL. If it was never \
         deployed, workers/{worker}/modal_app.py does that and prints the address",
        worker.to_uppercase()
    )
}

/// Whether a URL's host is this machine.
fn is_loopback(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#', '\\']).next().unwrap_or("");
    let host = authority.rsplit('@').next().unwrap_or("");
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// One generation request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenRequest {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
    /// Local images, read by `forge.generate` from `image_path` / `image_paths`, so a reference
    /// never has to be hosted anywhere first. The first is the main view.
    #[serde(skip)]
    pub images: Vec<ImageInput>,
    /// Provider-specific extras passed through (e.g. `art_style`, `voice_id`, `duration_seconds`).
    #[serde(default)]
    pub options: Value,
}

/// A local reference image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageInput {
    /// `png`, `jpg` or `webp`.
    pub ext: String,
    pub bytes: Vec<u8>,
}

impl ImageInput {
    /// The image as a `data:` URI, for APIs that take one in place of a URL.
    pub fn data_uri(&self) -> String {
        use base64::Engine as _;
        let mime = if self.ext == "jpg" { "jpeg" } else { self.ext.as_str() };
        format!("data:image/{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(&self.bytes))
    }
}

/// A produced file: where to get it and what to call it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutFile {
    /// File extension (`glb`, `spz`, `mp3`, `png`).
    pub ext: String,
    /// Suffix added to the asset name (`""` for the main file, `"_collider"` ...).
    pub suffix: String,
    pub url: Option<String>,
    #[serde(skip)]
    pub bytes: Option<Vec<u8>>,
}

/// The state of a provider job.
#[derive(Clone, Debug, PartialEq)]
pub enum JobState {
    Pending { progress: f32 },
    Done(Vec<OutFile>),
    Failed(String),
}

/// A generation service.
pub trait Provider: Send {
    fn name(&self) -> &'static str;
    /// The environment variable holding the key.
    fn key_env(&self) -> &'static str;
    fn kinds(&self) -> &'static [Kind];
    /// Whether it can be picked without being named. A worker of ours has no address until it is deployed.
    fn ready(&self) -> bool {
        true
    }
    /// Starts a job. Returns a provider job id, or the finished files for synchronous APIs.
    fn submit(&self, http: &dyn Http, key: &str, kind: Kind, req: &GenRequest) -> Result<Result<String, Vec<OutFile>>>;
    fn poll(&self, http: &dyn Http, key: &str, kind: Kind, job: &str) -> Result<JobState>;
}

fn check(res: &Response, provider: &str) -> Result<()> {
    if res.status == 401 || res.status == 403 {
        bail!(
            "{provider} rejected the API key (HTTP {}); check it in the environment or ~/.velay/keys.json",
            res.status
        );
    }
    if res.status == 402 || res.status == 429 {
        bail!(
            "{provider} refused the request (HTTP {}): out of credits or rate limited: {}",
            res.status,
            String::from_utf8_lossy(&res.body)
        );
    }
    if !(200..300).contains(&res.status) {
        bail!(
            "{provider} returned HTTP {}: {}",
            res.status,
            String::from_utf8_lossy(&res.body[..res.body.len().min(400)])
        );
    }
    Ok(())
}

fn bearer(key: &str) -> Vec<(String, String)> {
    vec![("Authorization".into(), format!("Bearer {key}")), ("Content-Type".into(), "application/json".into())]
}

/// Merges `options` into a JSON body (options win), so agents can pass provider extras.
fn with_options(mut body: Value, options: &Value) -> Value {
    if let (Some(b), Some(o)) = (body.as_object_mut(), options.as_object()) {
        for (k, v) in o {
            b.insert(k.clone(), v.clone());
        }
    }
    body
}

/// Every string in a JSON tree that looks like a URL ending in one of `exts`.
fn find_urls(v: &Value, exts: &[&str], out: &mut Vec<String>) {
    match v {
        Value::String(s) if s.starts_with("http") => {
            let path = s.split('?').next().unwrap_or(s).to_ascii_lowercase();
            if exts.iter().any(|e| path.ends_with(&format!(".{e}"))) {
                out.push(s.clone());
            }
        }
        Value::Array(a) => a.iter().for_each(|x| find_urls(x, exts, out)),
        Value::Object(o) => o.values().for_each(|x| find_urls(x, exts, out)),
        _ => {}
    }
}

/// Meshy: text → mesh, image → mesh, text → texture image.
pub struct Meshy {
    pub base: String,
}

impl Default for Meshy {
    fn default() -> Self {
        Meshy { base: "https://api.meshy.ai".into() }
    }
}

impl Meshy {
    /// The prefix on a job id that came from the multi-image endpoint, which polls elsewhere.
    const MULTI: &'static str = "multi:";

    fn path(kind: Kind) -> &'static str {
        match kind {
            Kind::ImageToMesh => "/openapi/v1/image-to-3d",
            Kind::TextToTexture => "/openapi/v1/text-to-image",
            _ => "/openapi/v2/text-to-3d",
        }
    }
}

impl Provider for Meshy {
    fn name(&self) -> &'static str {
        "meshy"
    }
    fn key_env(&self) -> &'static str {
        "MESHY_API_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToMesh, Kind::ImageToMesh, Kind::TextToTexture]
    }
    fn submit(&self, http: &dyn Http, key: &str, kind: Kind, req: &GenRequest) -> Result<Result<String, Vec<OutFile>>> {
        // Several views of one object go to the multi-image endpoint; its first image is the front.
        let multi = kind == Kind::ImageToMesh && req.images.len() > 1;
        if req.images.len() > 4 {
            bail!("Meshy takes at most 4 views of one object, got {}", req.images.len());
        }
        let body = match kind {
            Kind::ImageToMesh if multi => {
                json!({"image_urls": req.images.iter().map(ImageInput::data_uri).collect::<Vec<_>>(), "should_texture": true})
            }
            Kind::ImageToMesh => {
                let image = match req.images.first() {
                    Some(i) => i.data_uri(),
                    None => req.image_url.clone().context("image_to_mesh needs image_path or image_url")?,
                };
                json!({"image_url": image, "should_texture": true})
            }
            Kind::TextToTexture => json!({"ai_model": "nano-banana", "prompt": req.prompt}),
            _ => json!({"mode": "preview", "prompt": req.prompt, "art_style": "realistic", "should_remesh": true}),
        };
        let path = if multi { "/openapi/v1/multi-image-to-3d" } else { Self::path(kind) };
        let res = http.request(
            "POST",
            &format!("{}{path}", self.base),
            &bearer(key),
            Some(&with_options(body, &req.options)),
        )?;
        check(&res, "Meshy")?;
        let v = res.json()?;
        let id = v.get("result").and_then(Value::as_str).context("Meshy did not return a task id")?;
        Ok(Ok(if multi { format!("{}{id}", Self::MULTI) } else { id.to_string() }))
    }
    fn poll(&self, http: &dyn Http, key: &str, kind: Kind, job: &str) -> Result<JobState> {
        let url = match job.strip_prefix(Self::MULTI) {
            Some(id) => format!("{}/openapi/v1/multi-image-to-3d/{id}", self.base),
            None => format!("{}{}/{job}", self.base, Self::path(kind)),
        };
        let res = http.request("GET", &url, &bearer(key), None)?;
        check(&res, "Meshy")?;
        let v = res.json()?;
        let status = v.get("status").and_then(Value::as_str).unwrap_or("PENDING");
        Ok(match status {
            "SUCCEEDED" => {
                let mut urls = vec![];
                if kind == Kind::TextToTexture {
                    find_urls(&v, &["png", "jpg", "jpeg", "webp"], &mut urls);
                } else if let Some(u) = v.pointer("/model_urls/glb").and_then(Value::as_str) {
                    urls.push(u.to_string());
                } else {
                    find_urls(&v, &["glb"], &mut urls);
                }
                let url = urls.into_iter().next().context("Meshy finished but returned no file URL")?;
                let ext = if kind == Kind::TextToTexture { "png" } else { "glb" };
                JobState::Done(vec![OutFile { ext: ext.into(), suffix: String::new(), url: Some(url), bytes: None }])
            }
            "FAILED" | "CANCELED" | "EXPIRED" => {
                JobState::Failed(v.pointer("/task_error/message").and_then(Value::as_str).unwrap_or(status).to_string())
            }
            _ => {
                JobState::Pending { progress: v.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32 / 100.0 }
            }
        })
    }
}

/// Tripo: text → mesh, image → mesh.
pub struct Tripo {
    pub base: String,
}

impl Default for Tripo {
    fn default() -> Self {
        Tripo { base: "https://api.tripo3d.ai".into() }
    }
}

impl Provider for Tripo {
    fn name(&self) -> &'static str {
        "tripo"
    }
    fn key_env(&self) -> &'static str {
        "TRIPO_API_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToMesh, Kind::ImageToMesh]
    }
    fn submit(&self, http: &dyn Http, key: &str, kind: Kind, req: &GenRequest) -> Result<Result<String, Vec<OutFile>>> {
        let body = match kind {
            Kind::ImageToMesh => {
                if !req.images.is_empty() {
                    bail!("the Tripo adapter needs a public image_url; use provider \"meshy\" for a local image_path");
                }
                let url = req.image_url.clone().context("image_to_mesh needs image_url")?;
                let ty = if url.to_ascii_lowercase().contains(".png") { "png" } else { "jpg" };
                json!({"type": "image_to_model", "file": {"type": ty, "url": url}})
            }
            _ => json!({"type": "text_to_model", "prompt": req.prompt}),
        };
        let res = http.request(
            "POST",
            &format!("{}/v2/openapi/task", self.base),
            &bearer(key),
            Some(&with_options(body, &req.options)),
        )?;
        check(&res, "Tripo")?;
        let v = res.json()?;
        let id = v.pointer("/data/task_id").and_then(Value::as_str).context("Tripo did not return a task id")?;
        Ok(Ok(id.to_string()))
    }
    fn poll(&self, http: &dyn Http, key: &str, _kind: Kind, job: &str) -> Result<JobState> {
        let res = http.request("GET", &format!("{}/v2/openapi/task/{job}", self.base), &bearer(key), None)?;
        check(&res, "Tripo")?;
        let v = res.json()?;
        let d = v.get("data").cloned().unwrap_or_default();
        Ok(match d.get("status").and_then(Value::as_str).unwrap_or("queued") {
            "success" => {
                let mut urls = vec![];
                for p in ["/output/pbr_model", "/output/model", "/result/pbr_model/url", "/result/model/url"] {
                    if let Some(u) = d.pointer(p).and_then(Value::as_str) {
                        urls.push(u.to_string());
                    }
                }
                if urls.is_empty() {
                    find_urls(&d, &["glb"], &mut urls);
                }
                let url = urls.into_iter().next().context("Tripo finished but returned no model URL")?;
                JobState::Done(vec![OutFile { ext: "glb".into(), suffix: String::new(), url: Some(url), bytes: None }])
            }
            "failed" | "cancelled" | "banned" | "expired" | "unknown" => {
                JobState::Failed(format!("Tripo task {job} failed"))
            }
            _ => {
                JobState::Pending { progress: d.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32 / 100.0 }
            }
        })
    }
}

/// World Labs Marble: text → Gaussian-splat world plus a collider mesh.
pub struct Marble {
    pub base: String,
}

impl Default for Marble {
    fn default() -> Self {
        Marble { base: "https://api.worldlabs.ai".into() }
    }
}

impl Marble {
    /// Uploads a local image as a media asset (free of credits); returns its id.
    fn upload(&self, http: &dyn Http, headers: &[(String, String)], image: &ImageInput) -> Result<String> {
        let body = json!({"file_name": format!("reference.{}", image.ext), "kind": "image", "extension": image.ext});
        let res = http.request(
            "POST",
            &format!("{}/marble/v1/media-assets:prepare_upload", self.base),
            headers,
            Some(&body),
        )?;
        check(&res, "World Labs")?;
        let v = res.json()?;
        let id = v.pointer("/media_asset/id").or_else(|| v.pointer("/media_asset/media_asset_id"));
        let id = id.and_then(Value::as_str).context("World Labs prepare_upload returned no media asset id")?;
        let url = v
            .pointer("/upload_info/upload_url")
            .and_then(Value::as_str)
            .context("World Labs prepare_upload returned no upload URL")?;
        let required: Vec<(String, String)> = v
            .pointer("/upload_info/required_headers")
            .and_then(Value::as_object)
            .map(|o| o.iter().filter_map(|(k, h)| Some((k.clone(), h.as_str()?.to_string()))).collect())
            .unwrap_or_default();
        let res = http.put(url, &required, &image.bytes)?;
        check(&res, "World Labs upload")?;
        Ok(id.to_string())
    }

    /// A finished world's files: the splats (largest first, so it is the main file), the collider,
    /// the panorama, and `_meta.json` with the world's scale, which the splats can't be placed without.
    fn world_files(world: &Value) -> Vec<OutFile> {
        let mut files = Vec::new();
        let url = |p: &str| world.pointer(p).and_then(Value::as_str).filter(|u| u.starts_with("http"));
        for (tier, suffix) in [("full_res", ""), ("500k", "_500k"), ("100k", "_100k")] {
            if let Some(u) = url(&format!("/assets/splats/spz_urls/{tier}")) {
                files.push(OutFile { ext: "spz".into(), suffix: suffix.into(), url: Some(u.into()), bytes: None });
            }
        }
        // Older or differently shaped replies: any splat URL, preferring the fullest.
        if files.is_empty() {
            let mut splats = vec![];
            find_urls(world, &["spz", "ply"], &mut splats);
            if let Some(u) = splats.iter().find(|u| u.contains("full")).or(splats.last()) {
                let ext = if u.split('?').next().unwrap_or(u).ends_with(".ply") { "ply" } else { "spz" };
                files.push(OutFile { ext: ext.into(), suffix: String::new(), url: Some(u.clone()), bytes: None });
            }
        }
        if !files.is_empty() {
            let meta = json!({
                "world_id": world.get("world_id").or_else(|| world.get("id")),
                "caption": world.pointer("/assets/caption"),
                "semantics": world.pointer("/assets/splats/semantics_metadata"),
                "convention": "marble_raw_opencv",
            });
            let bytes = serde_json::to_vec_pretty(&meta).unwrap_or_default();
            files.push(OutFile { ext: "json".into(), suffix: "_meta".into(), url: None, bytes: Some(bytes) });
        }
        let collider = url("/assets/mesh/collider_mesh_url").map(str::to_string).or_else(|| {
            let mut meshes = vec![];
            find_urls(world, &["glb"], &mut meshes);
            meshes.into_iter().next()
        });
        if let Some(u) = collider {
            files.push(OutFile { ext: "glb".into(), suffix: "_collider".into(), url: Some(u), bytes: None });
        }
        if let Some(u) = url("/assets/imagery/pano_url") {
            let path = u.split('?').next().unwrap_or(u).to_ascii_lowercase();
            let ext =
                ["png", "webp", "jpg", "jpeg"].into_iter().find(|e| path.ends_with(&format!(".{e}"))).unwrap_or("png");
            files.push(OutFile { ext: ext.into(), suffix: "_pano".into(), url: Some(u.into()), bytes: None });
        }
        files
    }
}

impl Provider for Marble {
    fn name(&self) -> &'static str {
        "marble"
    }
    fn key_env(&self) -> &'static str {
        "WORLDLABS_API_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToWorld]
    }
    fn submit(
        &self,
        http: &dyn Http,
        key: &str,
        _kind: Kind,
        req: &GenRequest,
    ) -> Result<Result<String, Vec<OutFile>>> {
        let headers =
            vec![("WLT-Api-Key".to_string(), key.to_string()), ("Content-Type".into(), "application/json".into())];
        if req.images.len() > 1 {
            bail!("the Marble adapter takes one image per world, got {}", req.images.len());
        }
        // A local image is uploaded first and referred to by its media asset id.
        let image = match (req.images.first(), &req.image_url) {
            (Some(image), _) => {
                Some(json!({"source": "media_asset", "media_asset_id": self.upload(http, &headers, image)?}))
            }
            (None, Some(uri)) => Some(json!({"source": "uri", "uri": uri})),
            (None, None) => None,
        };
        let mut prompt = match image {
            Some(image_prompt) => json!({"type": "image", "image_prompt": image_prompt}),
            None => json!({"type": "text"}),
        };
        // Optional with an image: without one the API writes its own caption.
        if !req.prompt.is_empty() {
            prompt["text_prompt"] = json!(req.prompt);
        }
        let name: String = req.prompt.chars().take(60).collect();
        let name = if name.is_empty() { "Velay world".to_string() } else { name };
        let body = with_options(json!({"display_name": name, "world_prompt": prompt}), &req.options);
        let res = http.request("POST", &format!("{}/marble/v1/worlds:generate", self.base), &headers, Some(&body))?;
        check(&res, "World Labs")?;
        let v = res.json()?;
        let id = v
            .get("operation_id")
            .or_else(|| v.get("name"))
            .or_else(|| v.get("id"))
            .and_then(Value::as_str)
            .context("World Labs did not return an operation id")?;
        Ok(Ok(id.to_string()))
    }
    fn poll(&self, http: &dyn Http, key: &str, _kind: Kind, job: &str) -> Result<JobState> {
        let headers = vec![("WLT-Api-Key".to_string(), key.to_string())];
        let res = http.request("GET", &format!("{}/marble/v1/operations/{job}", self.base), &headers, None)?;
        check(&res, "World Labs")?;
        let v = res.json()?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            return Ok(JobState::Failed(err.to_string()));
        }
        if !v.get("done").and_then(Value::as_bool).unwrap_or(false) {
            return Ok(JobState::Pending {
                progress: v.pointer("/metadata/progress").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            });
        }
        // The finished operation carries a snapshot of the world; if it has no assets, ask for the world.
        let mut world = v.get("response").cloned().unwrap_or_else(|| v.clone());
        if world.get("assets").is_none()
            && let Some(id) = world.get("world_id").or_else(|| v.pointer("/metadata/world_id")).and_then(Value::as_str)
        {
            let res = http.request("GET", &format!("{}/marble/v1/worlds/{id}", self.base), &headers, None)?;
            check(&res, "World Labs")?;
            world = res.json()?;
        }
        let files = Self::world_files(&world);
        if files.is_empty() {
            return Ok(JobState::Failed("World Labs finished but returned no splat or mesh URLs".into()));
        }
        Ok(JobState::Done(files))
    }
}

/// ElevenLabs: sound effects, music and voice. Synchronous: the response is the audio.
pub struct ElevenLabs {
    pub base: String,
}

impl Default for ElevenLabs {
    fn default() -> Self {
        ElevenLabs { base: "https://api.elevenlabs.io".into() }
    }
}

impl Provider for ElevenLabs {
    fn name(&self) -> &'static str {
        "elevenlabs"
    }
    fn key_env(&self) -> &'static str {
        "ELEVENLABS_API_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToSfx, Kind::TextToMusic, Kind::TextToVoice]
    }
    fn submit(&self, http: &dyn Http, key: &str, kind: Kind, req: &GenRequest) -> Result<Result<String, Vec<OutFile>>> {
        let headers =
            vec![("xi-api-key".to_string(), key.to_string()), ("Content-Type".into(), "application/json".into())];
        let (url, body) = match kind {
            Kind::TextToSfx => (format!("{}/v1/sound-generation", self.base), json!({"text": req.prompt})),
            Kind::TextToMusic => {
                (format!("{}/v1/music", self.base), json!({"prompt": req.prompt, "music_length_ms": 30000}))
            }
            _ => {
                // A calm, warm narrator by default; agents pass voice_id for others.
                let voice = req.options.get("voice_id").and_then(Value::as_str).unwrap_or("JBFqnCBsd6RMkjVDRZzb");
                (
                    format!("{}/v1/text-to-speech/{voice}", self.base),
                    json!({"text": req.prompt, "model_id": "eleven_multilingual_v2"}),
                )
            }
        };
        let mut opts = req.options.clone();
        if let Some(o) = opts.as_object_mut() {
            o.remove("voice_id");
        }
        let res = http.request("POST", &url, &headers, Some(&with_options(body, &opts)))?;
        check(&res, "ElevenLabs")?;
        if res.content_type.contains("json") {
            bail!("ElevenLabs returned JSON instead of audio: {}", String::from_utf8_lossy(&res.body));
        }
        Ok(Err(vec![OutFile { ext: "mp3".into(), suffix: String::new(), url: None, bytes: Some(res.body) }]))
    }
    fn poll(&self, _: &dyn Http, _: &str, _: Kind, job: &str) -> Result<JobState> {
        Ok(JobState::Failed(format!("ElevenLabs jobs are synchronous; {job} has nothing to poll")))
    }
}

/// Google's Gemini image models: text → image (a painted portrait for the hero face tier,
/// concept art, reference). Synchronous: the reply carries the image. Always saved as PNG.
/// `options`: `model` (default [`Google::MODEL`]), `aspect_ratio` (default `3:4`, a portrait).
/// `forge.generate`'s `reference_images` arrive as `options.reference_images` and are sent
/// inline ahead of the prompt.
pub struct Google {
    pub base: String,
}

impl Google {
    /// The default image model (Nano Banana 2).
    pub const MODEL: &'static str = "gemini-3.1-flash-image";
}

impl Default for Google {
    fn default() -> Self {
        Google { base: "https://generativelanguage.googleapis.com".into() }
    }
}

/// Every base64 image in a Gemini reply: `inlineData {mimeType, data}` parts (generateContent)
/// or `{type: "image", data, mime_type}` items (the interactions shape), wherever they sit.
fn gemini_images(v: &Value, out: &mut Vec<(String, String)>) {
    match v {
        Value::Object(o) => {
            for key in ["inlineData", "inline_data"] {
                if let Some(d) = o.get(key) {
                    let mime = d.get("mimeType").or_else(|| d.get("mime_type")).and_then(Value::as_str).unwrap_or("");
                    if let (true, Some(data)) = (mime.starts_with("image/"), d.get("data").and_then(Value::as_str)) {
                        out.push((mime.to_string(), data.to_string()));
                    }
                }
            }
            if o.get("type").and_then(Value::as_str) == Some("image")
                && let Some(data) = o.get("data").and_then(Value::as_str)
            {
                let mime =
                    o.get("mime_type").or_else(|| o.get("mimeType")).and_then(Value::as_str).unwrap_or("image/png");
                out.push((mime.to_string(), data.to_string()));
            }
            o.iter()
                .filter(|(k, _)| !["inlineData", "inline_data"].contains(&k.as_str()))
                .for_each(|(_, x)| gemini_images(x, out));
        }
        Value::Array(a) => a.iter().for_each(|x| gemini_images(x, out)),
        _ => {}
    }
}

impl Provider for Google {
    fn name(&self) -> &'static str {
        "google"
    }
    fn key_env(&self) -> &'static str {
        "GEMINI_API_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToImage]
    }
    fn submit(
        &self,
        http: &dyn Http,
        key: &str,
        _kind: Kind,
        req: &GenRequest,
    ) -> Result<Result<String, Vec<OutFile>>> {
        use base64::Engine as _;
        let model = req.options.get("model").and_then(Value::as_str).unwrap_or(Self::MODEL);
        let aspect = req.options.get("aspect_ratio").and_then(Value::as_str).unwrap_or("3:4");
        let url = format!("{}/v1beta/models/{model}:generateContent", self.base);
        let headers =
            vec![("x-goog-api-key".to_string(), key.to_string()), ("Content-Type".into(), "application/json".into())];
        // Reference images first, then the instruction (Gemini reads parts in order).
        let mut parts: Vec<Value> = req
            .options
            .get("reference_images")
            .and_then(Value::as_array)
            .map(|refs| {
                refs.iter().map(|r| json!({"inlineData": {"mimeType": r["mime_type"], "data": r["data"]}})).collect()
            })
            .unwrap_or_default();
        parts.push(json!({"text": req.prompt}));
        let body = json!({
            "contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect}},
        });
        let res = http.request("POST", &url, &headers, Some(&body))?;
        check(&res, "Google")?;
        let v = res.json()?;
        let mut found = Vec::new();
        gemini_images(&v, &mut found);
        let Some((mime, data)) = found.into_iter().next() else {
            // A refusal or a text-only answer: pass on what the model said.
            bail!("Google returned no image: {}", &v.to_string()[..v.to_string().len().min(400)]);
        };
        let raw =
            base64::engine::general_purpose::STANDARD.decode(data.trim()).context("Google image data is not base64")?;
        let png = if mime == "image/png" {
            raw
        } else {
            let img = image::load_from_memory(&raw).with_context(|| format!("Google returned an unreadable {mime}"))?;
            let mut out = std::io::Cursor::new(Vec::new());
            img.write_to(&mut out, image::ImageFormat::Png)?;
            out.into_inner()
        };
        Ok(Err(vec![OutFile { ext: "png".into(), suffix: String::new(), url: None, bytes: Some(png) }]))
    }
    fn poll(&self, _: &dyn Http, _: &str, _: Kind, job: &str) -> Result<JobState> {
        Ok(JobState::Failed(format!("Google image jobs are synchronous; {job} has nothing to poll")))
    }
}

/// Our own world generator (open models, `workers/world`) on a rented GPU: words or a picture ->
/// a Gaussian-splat world with a collider, in the same files as Marble's.
///
/// `POST /v1/worlds {prompt, image_base64?, ...}` -> `{job_id}`, `GET /v1/jobs/{id}` -> `{status:
/// pending|done|failed, progress, error, files}`, and `GET /v1/jobs/{id}/{file}`. The world comes
/// ready to place: Y up, metres, the ground at y = 0 under its origin.
#[derive(Default)]
pub struct World {
    /// A fixed address, or `None` for the one this machine is set up with.
    pub base: Option<String>,
}

impl World {
    fn base(&self) -> String {
        self.base.clone().unwrap_or_else(|| worker_url("world"))
    }
}

impl Provider for World {
    fn name(&self) -> &'static str {
        "world"
    }
    fn key_env(&self) -> &'static str {
        "VELAY_WORLD_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToWorld]
    }
    fn ready(&self) -> bool {
        !self.base().is_empty()
    }
    fn submit(
        &self,
        http: &dyn Http,
        key: &str,
        _kind: Kind,
        req: &GenRequest,
    ) -> Result<Result<String, Vec<OutFile>>> {
        use base64::Engine as _;
        if self.base().is_empty() {
            bail!(no_address("world"));
        }
        if req.images.len() > 1 {
            bail!("the world worker takes one image per world, got {}", req.images.len());
        }
        let mut body = json!({"prompt": req.prompt});
        match (req.images.first(), &req.image_url) {
            (Some(image), _) => {
                body["image_base64"] = json!(base64::engine::general_purpose::STANDARD.encode(&image.bytes));
            }
            (None, Some(_)) => bail!("the world worker takes a local image_path, not an image_url"),
            (None, None) => {}
        }
        let body = with_options(body, &req.options);
        let res = http.request("POST", &format!("{}/v1/worlds", self.base()), &bearer(key), Some(&body)).with_context(
            || format!("no world worker at {} (from VELAY_WORLD_URL or platform_set_worker)", self.base()),
        )?;
        check(&res, "the world worker")?;
        let v = res.json()?;
        let id = v.get("job_id").and_then(Value::as_str).context("the world worker returned no job_id")?;
        Ok(Ok(id.to_string()))
    }
    fn poll(&self, http: &dyn Http, key: &str, _kind: Kind, job: &str) -> Result<JobState> {
        let at = format!("{}/v1/jobs/{job}", self.base());
        let res = http.request("GET", &at, &bearer(key), None)?;
        if res.status == 404 {
            return Ok(JobState::Failed("the world worker no longer has this world (it keeps them a week)".into()));
        }
        check(&res, "the world worker")?;
        let v = res.json()?;
        match v.get("status").and_then(Value::as_str).unwrap_or("pending") {
            "done" => {}
            "failed" => {
                return Ok(JobState::Failed(v.get("error").and_then(Value::as_str).unwrap_or("failed").to_string()));
            }
            _ => {
                let progress = v.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                return Ok(JobState::Pending { progress });
            }
        }
        // The full splats come first in the worker's list, which makes them the main file.
        let names = v.get("files").and_then(Value::as_array).context("the finished world lists no files")?;
        let mut files = Vec::new();
        for name in names.iter().filter_map(Value::as_str) {
            let Some((suffix, ext)) = name.strip_prefix("world").and_then(|n| n.rsplit_once('.')) else {
                bail!("the world worker returned a file the engine doesn't know: {name:?}");
            };
            // Names become paths in the project, so they stay plain.
            if !format!("{suffix}{ext}").chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                bail!("the world worker returned a file with a bad name: {name:?}");
            }
            // Downloaded here because the worker guards its files with the key.
            let file = http.request("GET", &format!("{at}/{name}"), &bearer(key), None)?;
            check(&file, "the world worker")?;
            // No url: it would be saved with the asset, and the worker's address is private.
            files.push(OutFile { ext: ext.into(), suffix: suffix.into(), url: None, bytes: Some(file.body) });
        }
        Ok(JobState::Done(files))
    }
}

/// TRELLIS.2 (Microsoft, open weights) through a Velay GPU worker: image -> textured mesh.
///
/// The worker speaks a small contract Velay owns, so the engine never depends on where the
/// model runs: `POST /v1/image_to_3d {image_base64, ext, resolution, seed}` -> `{job_id}`,
/// `GET /v1/jobs/{id}` -> `{status: pending|done|failed, progress, error}`, and
/// `GET /v1/jobs/{id}/model.glb`. `workers/trellis/worker.py` implements it today by calling
/// Microsoft's TRELLIS.2 demo with your Hugging Face token, or by running the model on a GPU we
/// rent (`workers/trellis/modal_app.py`). The key is the worker's own (`VELAY_TRELLIS_KEY`, or
/// `trellis` in `keys.json`); a worker on this machine is sent the Hugging Face token first.
#[derive(Default)]
pub struct Trellis {
    /// A fixed address, or `None` for the one this machine is set up with.
    pub base: Option<String>,
}

impl Trellis {
    fn base(&self) -> String {
        self.base.clone().unwrap_or_else(trellis_base)
    }
}

impl Provider for Trellis {
    fn name(&self) -> &'static str {
        "trellis"
    }
    fn key_env(&self) -> &'static str {
        "VELAY_TRELLIS_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::ImageToMesh]
    }
    fn submit(
        &self,
        http: &dyn Http,
        key: &str,
        _kind: Kind,
        req: &GenRequest,
    ) -> Result<Result<String, Vec<OutFile>>> {
        use base64::Engine as _;
        let [image] = req.images.as_slice() else {
            bail!("the TRELLIS worker takes one image (image_path); got {}", req.images.len())
        };
        let body = with_options(
            json!({
                "image_base64": base64::engine::general_purpose::STANDARD.encode(&image.bytes),
                "ext": image.ext,
                "resolution": 1024,
                "seed": 0,
            }),
            &req.options,
        );
        let res = http
            .request("POST", &format!("{}/v1/image_to_3d", self.base()), &bearer(key), Some(&body))
            .with_context(|| {
                format!(
                    "no TRELLIS worker at {}: start one with `python3 workers/trellis/worker.py` (or give a deployed one's address with platform_set_worker or VELAY_TRELLIS_URL)",
                    self.base()
                )
            })?;
        check(&res, "TRELLIS worker")?;
        let v = res.json()?;
        let id = v.get("job_id").and_then(Value::as_str).context("the TRELLIS worker returned no job_id")?;
        Ok(Ok(id.to_string()))
    }
    fn poll(&self, http: &dyn Http, key: &str, _kind: Kind, job: &str) -> Result<JobState> {
        let res = http.request("GET", &format!("{}/v1/jobs/{job}", self.base()), &bearer(key), None)?;
        check(&res, "TRELLIS worker")?;
        let v = res.json()?;
        Ok(match v.get("status").and_then(Value::as_str).unwrap_or("pending") {
            "done" => {
                // Downloaded here because the worker guards the file with its key, and the forge
                // downloads a `url` without one (the other providers' links are already signed).
                let url = format!("{}/v1/jobs/{job}/model.glb", self.base());
                let glb = http.request("GET", &url, &bearer(key), None)?;
                check(&glb, "TRELLIS worker")?;
                JobState::Done(vec![OutFile {
                    ext: "glb".into(),
                    suffix: String::new(),
                    url: Some(url),
                    bytes: Some(glb.body),
                }])
            }
            "failed" => JobState::Failed(v.get("error").and_then(Value::as_str).unwrap_or("failed").to_string()),
            _ => JobState::Pending { progress: v.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32 },
        })
    }
}

/// Our own image generator (an open model, `workers/image`) on a rented GPU: words, and reference
/// pictures, -> a PNG.
///
/// `POST /v1/text_to_image {prompt, aspect_ratio, seed, reference_images?}` -> `{job_id}`,
/// `GET /v1/jobs/{id}` -> `{status: pending|done|failed, progress, error}`, and
/// `GET /v1/jobs/{id}/image.png`.
#[derive(Default)]
pub struct ImageWorker {
    /// A fixed address, or `None` for the one this machine is set up with.
    pub base: Option<String>,
}

impl ImageWorker {
    fn base(&self) -> String {
        self.base.clone().unwrap_or_else(|| worker_url("image"))
    }
}

impl Provider for ImageWorker {
    fn name(&self) -> &'static str {
        "image"
    }
    fn key_env(&self) -> &'static str {
        "VELAY_IMAGE_KEY"
    }
    fn kinds(&self) -> &'static [Kind] {
        &[Kind::TextToImage]
    }
    fn ready(&self) -> bool {
        !self.base().is_empty()
    }
    fn submit(
        &self,
        http: &dyn Http,
        key: &str,
        _kind: Kind,
        req: &GenRequest,
    ) -> Result<Result<String, Vec<OutFile>>> {
        if self.base().is_empty() {
            bail!(no_address("image"));
        }
        if req.prompt.trim().is_empty() {
            bail!("the image worker needs a \"prompt\"");
        }
        if !req.images.is_empty() || req.image_url.is_some() {
            bail!("text_to_image takes pictures as reference_images (project paths), not image_path or image_url");
        }
        if let Some(model) = req.options.get("model") {
            bail!(
                "the image worker has one model, so it can't use {model}; name a provider that has it, such as \"google\""
            );
        }
        let body = with_options(json!({"prompt": req.prompt, "aspect_ratio": "3:4", "seed": 0}), &req.options);
        let res = http
            .request("POST", &format!("{}/v1/text_to_image", self.base()), &bearer(key), Some(&body))
            .with_context(|| {
                format!("no image worker at {} (from VELAY_IMAGE_URL or platform_set_worker)", self.base())
            })?;
        check(&res, "the image worker")?;
        let v = res.json()?;
        let id = v.get("job_id").and_then(Value::as_str).context("the image worker returned no job_id")?;
        Ok(Ok(id.to_string()))
    }
    fn poll(&self, http: &dyn Http, key: &str, _kind: Kind, job: &str) -> Result<JobState> {
        let at = format!("{}/v1/jobs/{job}", self.base());
        let res = http.request("GET", &at, &bearer(key), None)?;
        if res.status == 404 {
            // Jobs live in the worker's memory, and it stops when idle: asking again can't help.
            return Ok(JobState::Failed("the image worker stopped before the picture was fetched; ask again".into()));
        }
        check(&res, "the image worker")?;
        let v = res.json()?;
        Ok(match v.get("status").and_then(Value::as_str).unwrap_or("pending") {
            "done" => {
                // Downloaded here because the worker guards the file with its key.
                let png = http.request("GET", &format!("{at}/image.png"), &bearer(key), None)?;
                check(&png, "the image worker")?;
                // No url: it would be saved with the asset, and the worker's address is private.
                JobState::Done(vec![OutFile {
                    ext: "png".into(),
                    suffix: String::new(),
                    url: None,
                    bytes: Some(png.body),
                }])
            }
            "failed" => JobState::Failed(v.get("error").and_then(Value::as_str).unwrap_or("failed").to_string()),
            _ => JobState::Pending { progress: v.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32 },
        })
    }
}

/// The built-in providers, in preference order per kind.
pub fn builtin() -> Vec<Box<dyn Provider>> {
    vec![
        Box::new(Meshy::default()),
        Box::new(Tripo::default()),
        Box::new(Marble::default()),
        Box::new(World::default()),
        Box::new(ElevenLabs::default()),
        // Before Google: once the worker is set up, its pictures cost less than an API's.
        Box::new(ImageWorker::default()),
        Box::new(Google::default()),
        Box::new(Trellis::default()),
    ]
}

/// A job the forge is tracking.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub provider: String,
    pub kind: Kind,
    pub name: String,
    pub provider_job: String,
    pub status: String,
    pub progress: f32,
    /// The original params (for the manifest and for spawning on completion).
    pub params: Value,
    pub request_hash: String,
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
}

#[cfg(test)]
pub mod mock {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// (method, URL substring, responses in order).
    type Route = (String, String, Vec<Response>);
    /// (method, URL, JSON body) of each request made.
    type Sent = (String, String, Option<Value>);
    /// The `Authorization` header of each request made, in the same order.
    type Auth = Option<String>;

    /// Canned responses by URL substring, recording every request.
    #[derive(Clone, Default)]
    pub struct MockHttp {
        pub routes: Arc<Mutex<Vec<Route>>>,
        pub log: Arc<Mutex<Vec<Sent>>>,
        pub auth: Arc<Mutex<Vec<Auth>>>,
    }

    impl MockHttp {
        pub fn on(&self, method: &str, url_part: &str, responses: Vec<Response>) {
            self.routes.lock().unwrap().push((method.into(), url_part.into(), responses));
        }
        pub fn json(status: u16, v: Value) -> Response {
            Response { status, content_type: "application/json".into(), body: serde_json::to_vec(&v).unwrap() }
        }
        pub fn bytes(ct: &str, b: &[u8]) -> Response {
            Response { status: 200, content_type: ct.into(), body: b.to_vec() }
        }
        pub fn calls(&self) -> usize {
            self.log.lock().unwrap().len()
        }
    }

    impl Http for MockHttp {
        fn request(
            &self,
            method: &str,
            url: &str,
            headers: &[(String, String)],
            body: Option<&Value>,
        ) -> Result<Response> {
            let auth = headers.iter().find(|(k, _)| k == "Authorization").map(|(_, v)| v.clone());
            self.auth.lock().unwrap().push(auth);
            self.log.lock().unwrap().push((method.into(), url.into(), body.cloned()));
            let mut routes = self.routes.lock().unwrap();
            for (m, part, responses) in routes.iter_mut() {
                if m == method && url.contains(part.as_str()) && !responses.is_empty() {
                    // The last response repeats, so a "done" poll can be read many times.
                    return Ok(if responses.len() > 1 { responses.remove(0) } else { responses[0].clone() });
                }
            }
            bail!("mock: no route for {method} {url}")
        }

        fn put(&self, url: &str, headers: &[(String, String)], body: &[u8]) -> Result<Response> {
            let sent = json!({"bytes": body.len(), "headers": headers});
            self.request("PUT", url, &[], Some(&sent))
        }
    }

    #[test]
    fn marble_uploads_a_local_image_and_keeps_every_file_a_world_needs() {
        let http = MockHttp::default();
        http.on(
            "POST",
            "prepare_upload",
            vec![MockHttp::json(
                200,
                json!({"media_asset": {"id": "asset1"}, "upload_info": {"upload_url": "https://up/x", "upload_method": "PUT", "required_headers": {"x-goog": "1"}}}),
            )],
        );
        http.on("PUT", "https://up/x", vec![MockHttp::json(200, json!({}))]);
        http.on("POST", "worlds:generate", vec![MockHttp::json(200, json!({"operation_id": "op1", "done": false}))]);
        http.on(
            "GET",
            "operations/op1",
            vec![
                MockHttp::json(200, json!({"done": false, "metadata": {"progress": 0.5}})),
                MockHttp::json(
                    200,
                    json!({"done": true, "response": {"world_id": "w1", "assets": {
                        "caption": "a garden",
                        "splats": {
                            "spz_urls": {"100k": "https://f/a_100k.spz", "500k": "https://f/a_500k.spz", "full_res": "https://f/a_full.spz"},
                            "semantics_metadata": {"metric_scale_factor": 2.5, "ground_plane_offset": 0.4}
                        },
                        "mesh": {"collider_mesh_url": "https://f/c.glb"},
                        "imagery": {"pano_url": "https://f/p.webp?sig=1"}
                    }}}),
                ),
            ],
        );
        let m = Marble { base: "https://mock".into() };
        let req = GenRequest {
            images: vec![ImageInput { ext: "png".into(), bytes: vec![1, 2, 3] }],
            options: json!({"model": "marble-1.0-draft"}),
            ..Default::default()
        };
        let job = m.submit(&http, "k", Kind::TextToWorld, &req).unwrap().unwrap();
        assert_eq!(job, "op1");
        {
            let log = http.log.lock().unwrap();
            assert_eq!(log[1].0, "PUT");
            assert_eq!(log[1].2.as_ref().unwrap()["bytes"], 3);
            let body = log[2].2.as_ref().unwrap();
            assert_eq!(body["model"], "marble-1.0-draft");
            assert_eq!(body["world_prompt"]["image_prompt"]["media_asset_id"], "asset1");
            assert!(body["world_prompt"].get("text_prompt").is_none(), "the API captions an image on its own");
        }
        assert_eq!(m.poll(&http, "k", Kind::TextToWorld, "op1").unwrap(), JobState::Pending { progress: 0.5 });
        let JobState::Done(files) = m.poll(&http, "k", Kind::TextToWorld, "op1").unwrap() else { panic!("not done") };
        let names: Vec<String> = files.iter().map(|f| format!("{}.{}", f.suffix, f.ext)).collect();
        assert_eq!(names, [".spz", "_500k.spz", "_100k.spz", "_meta.json", "_collider.glb", "_pano.webp"]);
        assert_eq!(files[0].url.as_deref(), Some("https://f/a_full.spz"), "the fullest splats are the main file");
        let meta: Value = serde_json::from_slice(files[3].bytes.as_ref().unwrap()).unwrap();
        assert_eq!(meta["semantics"]["metric_scale_factor"], 2.5);
    }

    #[test]
    fn the_trellis_key_depends_on_where_the_worker_runs() {
        let find = |vars: &[(&str, &str)], file: Value, local| {
            let var = |n: &str| vars.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string());
            Keys::find("trellis", "VELAY_TRELLIS_KEY", var, &file, local)
        };
        let hf = [("HF_TOKEN", "hf_env")];
        let both = json!({"version": 1, "keys": {"trellis": "worker", "huggingface": "hf_file"}});
        // On this machine: the Hugging Face token, the environment's first.
        assert_eq!(find(&hf, both.clone(), true).as_deref(), Some("hf_env"));
        assert_eq!(find(&[], both.clone(), true).as_deref(), Some("hf_file"));
        assert_eq!(find(&[], json!({"HF_TOKEN": "hf_flat"}), true).as_deref(), Some("hf_flat"));
        assert_eq!(find(&[], json!({"trellis": "worker"}), true).as_deref(), Some("worker"));
        // Elsewhere: only the worker's own key.
        assert_eq!(find(&hf, both.clone(), false).as_deref(), Some("worker"));
        assert_eq!(find(&hf, json!({"huggingface": "hf_file", "HF_TOKEN": "x"}), false), None);
        // Its own variable wins everywhere.
        let own = [("HF_TOKEN", "hf_env"), ("VELAY_TRELLIS_KEY", "mine")];
        assert_eq!(find(&own, both.clone(), true).as_deref(), Some("mine"));
        assert_eq!(find(&own, both, false).as_deref(), Some("mine"));

        let marble = Keys::find("marble", "WORLDLABS_API_KEY", |_| None, &json!({"keys": {"worldlabs": "w"}}), true);
        assert_eq!(marble.as_deref(), Some("w"));

        for url in ["http://127.0.0.1:8765", "http://localhost/", "http://[::1]:8765", "HTTP://LOCALHOST:1"] {
            assert!(is_loopback(url), "{url}");
        }
        for url in ["https://w.modal.run", "http://127.0.0.1.evil.com", "http://localhost@evil.com", "http://10.0.0.2"]
        {
            assert!(!is_loopback(url), "{url}");
        }
    }

    #[test]
    fn world_worker_contract() {
        let http = MockHttp::default();
        http.on("GET", "/v1/jobs/j1/", vec![MockHttp::bytes("application/octet-stream", b"file")]);
        http.on("POST", "/v1/worlds", vec![MockHttp::json(200, json!({"job_id": "j1"}))]);
        http.on(
            "GET",
            "/v1/jobs/j1",
            vec![
                MockHttp::json(200, json!({"status": "pending", "progress": 0.4})),
                MockHttp::json(
                    200,
                    json!({"status": "done", "files": ["world.spz", "world_100k.spz", "world_meta.json", "world_collider.glb"]}),
                ),
                MockHttp::json(200, json!({"status": "done", "files": ["world/../../x.sh"]})),
                MockHttp::json(200, json!({"status": "failed", "error": "out of memory"})),
                MockHttp::json(404, json!({"error": "no such job"})),
            ],
        );
        let w = World { base: Some("http://worker".into()) };
        let kind = Kind::TextToWorld;
        let req = GenRequest {
            prompt: "a walled garden".into(),
            images: vec![ImageInput { ext: "png".into(), bytes: vec![1, 2, 3] }],
            options: json!({"seed": 7}),
            ..Default::default()
        };
        assert_eq!(w.submit(&http, "k", kind, &req).unwrap().unwrap(), "j1");
        assert_eq!(
            http.log.lock().unwrap()[0].2.as_ref().unwrap(),
            &json!({"prompt": "a walled garden", "image_base64": "AQID", "seed": 7})
        );
        assert_eq!(w.poll(&http, "k", kind, "j1").unwrap(), JobState::Pending { progress: 0.4 });
        let JobState::Done(files) = w.poll(&http, "k", kind, "j1").unwrap() else { panic!("not done") };
        let names: Vec<String> = files.iter().map(|f| format!("{}.{}", f.suffix, f.ext)).collect();
        assert_eq!(names, [".spz", "_100k.spz", "_meta.json", "_collider.glb"]);
        assert!(files.iter().all(|f| f.bytes.as_deref() == Some(&b"file"[..])));
        assert!(files.iter().all(|f| f.url.is_none()), "the worker's address stays out of the project");
        assert!(w.poll(&http, "k", kind, "j1").unwrap_err().to_string().contains("bad name"));
        assert_eq!(w.poll(&http, "k", kind, "j1").unwrap(), JobState::Failed("out of memory".into()));
        let JobState::Failed(gone) = w.poll(&http, "k", kind, "j1").unwrap() else { panic!("not failed") };
        assert!(gone.contains("a week"), "{gone}");
        assert!(http.auth.lock().unwrap().iter().all(|a| a.as_deref() == Some("Bearer k")));

        let nowhere = World { base: Some(String::new()) };
        assert!(!nowhere.ready() && w.ready());
        assert!(nowhere.submit(&http, "k", kind, &req).unwrap_err().to_string().contains("VELAY_WORLD_URL"));
        // One key usually guards both of our workers; the world's own comes first.
        let find = |file: Value| Keys::find("world", "VELAY_WORLD_KEY", |_| None, &file, false);
        assert_eq!(find(json!({"trellis": "t"})).as_deref(), Some("t"));
        assert_eq!(find(json!({"trellis": "t", "world": "w"})).as_deref(), Some("w"));
        assert_eq!(find(json!({"huggingface": "hf"})), None);
        assert_eq!(find(json!({"trellis": "hf_abc"})), None, "the person's token goes to no worker of ours");
        let token = |name: &str| (name == "VELAY_TRELLIS_KEY").then(|| "hf_abc".to_string());
        let found = Keys::find("world", "VELAY_WORLD_KEY", token, &json!({"trellis": "t"}), false);
        assert_eq!(found.as_deref(), Some("t"), "a token in one place doesn't hide the key in another");
    }

    #[test]
    fn trellis_worker_contract() {
        let http = MockHttp::default();
        http.on("GET", "/v1/jobs/j1/model.glb", vec![MockHttp::bytes("model/gltf-binary", b"glTF")]);
        http.on("POST", "/v1/image_to_3d", vec![MockHttp::json(200, json!({"job_id": "j1"}))]);
        http.on(
            "GET",
            "/v1/jobs/j1",
            vec![
                MockHttp::json(200, json!({"status": "pending", "progress": 0.4})),
                MockHttp::json(200, json!({"status": "done"})),
            ],
        );
        let t = Trellis { base: Some("http://worker".into()) };
        let req =
            GenRequest { images: vec![ImageInput { ext: "png".into(), bytes: vec![1, 2, 3] }], ..Default::default() };
        assert_eq!(t.submit(&http, "hf", Kind::ImageToMesh, &req).unwrap().unwrap(), "j1");
        assert_eq!(t.poll(&http, "hf", Kind::ImageToMesh, "j1").unwrap(), JobState::Pending { progress: 0.4 });
        let JobState::Done(files) = t.poll(&http, "hf", Kind::ImageToMesh, "j1").unwrap() else { panic!("not done") };
        assert_eq!(files[0].url.as_deref(), Some("http://worker/v1/jobs/j1/model.glb"));
        assert_eq!(files[0].bytes.as_deref(), Some(&b"glTF"[..]));
        // The worker refuses any call without its key, the download included.
        assert!(http.auth.lock().unwrap().iter().all(|a| a.as_deref() == Some("Bearer hf")));
        let log = http.log.lock().unwrap();
        assert_eq!(log[0].2.as_ref().unwrap()["image_base64"], "AQID");
        drop(log);
        let none = GenRequest::default();
        assert!(t.submit(&http, "hf", Kind::ImageToMesh, &none).unwrap_err().to_string().contains("one image"));
    }

    #[test]
    fn image_worker_contract() {
        let http = MockHttp::default();
        http.on("GET", "/v1/jobs/j1/image.png", vec![MockHttp::bytes("image/png", b"png")]);
        http.on("POST", "/v1/text_to_image", vec![MockHttp::json(200, json!({"job_id": "j1"}))]);
        http.on(
            "GET",
            "/v1/jobs/j1",
            vec![
                MockHttp::json(200, json!({"status": "pending", "progress": 0.5})),
                MockHttp::json(200, json!({"status": "done"})),
                MockHttp::json(200, json!({"status": "failed", "error": "out of memory"})),
                MockHttp::json(404, json!({"error": "no job j1"})),
            ],
        );
        let w = ImageWorker { base: Some("http://worker".into()) };
        let kind = Kind::TextToImage;
        let refs = json!([{"mime_type": "image/png", "data": "QQ=="}]);
        let req = GenRequest {
            prompt: "a brass lamp".into(),
            options: json!({"aspect_ratio": "1:1", "reference_images": refs}),
            ..Default::default()
        };
        assert_eq!(w.submit(&http, "k", kind, &req).unwrap().unwrap(), "j1");
        assert_eq!(
            http.log.lock().unwrap()[0].2.as_ref().unwrap(),
            &json!({"prompt": "a brass lamp", "aspect_ratio": "1:1", "seed": 0, "reference_images": refs})
        );
        assert_eq!(w.poll(&http, "k", kind, "j1").unwrap(), JobState::Pending { progress: 0.5 });
        let JobState::Done(files) = w.poll(&http, "k", kind, "j1").unwrap() else { panic!("not done") };
        assert_eq!((files[0].ext.as_str(), files[0].bytes.as_deref()), ("png", Some(&b"png"[..])));
        assert_eq!(files[0].url, None, "the worker's address stays out of the project");
        assert_eq!(w.poll(&http, "k", kind, "j1").unwrap(), JobState::Failed("out of memory".into()));
        let JobState::Failed(gone) = w.poll(&http, "k", kind, "j1").unwrap() else { panic!("not failed") };
        assert!(gone.contains("ask again"), "a worker that stopped has forgotten the job: {gone}");
        assert!(http.auth.lock().unwrap().iter().all(|a| a.as_deref() == Some("Bearer k")));

        let calls = http.calls();
        let picture = GenRequest { images: vec![ImageInput::default()], ..req.clone() };
        assert!(w.submit(&http, "k", kind, &picture).unwrap_err().to_string().contains("reference_images"));
        let gemini = GenRequest { options: json!({"model": "gemini-3.1-flash-image"}), ..req.clone() };
        assert!(w.submit(&http, "k", kind, &gemini).unwrap_err().to_string().contains("google"));
        let nowhere = ImageWorker { base: Some(String::new()) };
        assert!(!nowhere.ready() && w.ready());
        assert!(nowhere.submit(&http, "k", kind, &req).unwrap_err().to_string().contains("VELAY_IMAGE_URL"));
        assert_eq!(http.calls(), calls);

        let find = |file: Value| Keys::find("image", "VELAY_IMAGE_KEY", |_| None, &file, false);
        assert_eq!(find(json!({"trellis": "t"})).as_deref(), Some("t"));
        assert_eq!(find(json!({"trellis": "t", "image": "i"})).as_deref(), Some("i"));
        assert_eq!(find(json!({"huggingface": "hf"})), None);
        assert_eq!(find(json!({"trellis": "hf_abc"})), None, "the person's token goes to no worker of ours");
        let token = |n: &str| (n == "VELAY_TRELLIS_KEY").then(|| "hf_abc".to_string());
        let stored = Keys::find("image", "VELAY_IMAGE_KEY", token, &json!({"trellis": "t"}), false);
        assert_eq!(stored.as_deref(), Some("t"), "a token in the environment doesn't hide the worker's key");
    }

    #[test]
    fn meshy_sends_local_images_inline_and_several_views_to_the_multi_endpoint() {
        let image = ImageInput { ext: "png".into(), bytes: vec![1, 2, 3] };
        let m = Meshy { base: "https://mock".into() };
        let http = MockHttp::default();
        http.on("POST", "/multi-image-to-3d", vec![MockHttp::json(200, json!({"result": "t2"}))]);
        http.on("POST", "/image-to-3d", vec![MockHttp::json(200, json!({"result": "t1"}))]);
        http.on(
            "GET",
            "/multi-image-to-3d/t2",
            vec![MockHttp::json(200, json!({"status": "SUCCEEDED", "model_urls": {"glb": "https://f/m.glb"}}))],
        );

        let one = GenRequest { images: vec![image.clone()], ..Default::default() };
        assert_eq!(m.submit(&http, "k", Kind::ImageToMesh, &one).unwrap().unwrap(), "t1");
        let views = GenRequest { images: vec![image.clone(), image.clone()], ..Default::default() };
        let job = m.submit(&http, "k", Kind::ImageToMesh, &views).unwrap().unwrap();
        assert_eq!(job, "multi:t2");
        let JobState::Done(files) = m.poll(&http, "k", Kind::ImageToMesh, &job).unwrap() else { panic!("not done") };
        assert_eq!(files[0].url.as_deref(), Some("https://f/m.glb"));

        let log = http.log.lock().unwrap();
        assert_eq!(log[0].2.as_ref().unwrap()["image_url"], "data:image/png;base64,AQID");
        assert_eq!(log[1].2.as_ref().unwrap()["image_urls"].as_array().unwrap().len(), 2);
        drop(log);
        let five = GenRequest { images: vec![image; 5], ..Default::default() };
        assert!(m.submit(&http, "k", Kind::ImageToMesh, &five).unwrap_err().to_string().contains("at most 4"));
    }

    #[test]
    fn a_workers_address_comes_from_its_variable_then_the_saved_file() {
        let saved = json!({"image": "https://saved/"});
        let find = |var: Option<&str>, worker: &str| {
            let vars = |n: &str| (n == "VELAY_IMAGE_URL").then(|| var.map(str::to_string)).flatten();
            find_worker_url(worker, vars, &saved)
        };
        assert_eq!(find(None, "image"), "https://saved");
        assert_eq!(find(Some(""), "image"), "https://saved", "an empty variable is no address");
        assert_eq!(find(Some("https://env/"), "image"), "https://env");
        assert_eq!(find(Some("https://env"), "world"), "");
    }

    #[test]
    fn google_text_to_image_saves_png() {
        use base64::Engine as _;
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 4, image::Rgb([120, 80, 40]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let data = base64::engine::general_purpose::STANDARD.encode(png.get_ref());
        let http = MockHttp::default();
        http.on(
            "POST",
            ":generateContent",
            vec![MockHttp::json(
                200,
                json!({"candidates": [{"content": {"parts": [{"text": "here"}, {"inlineData": {"mimeType": "image/png", "data": data}}]}}]}),
            )],
        );
        let g = Google { base: "https://mock".into() };
        let req = GenRequest {
            prompt: "a Baroque head".into(),
            options: json!({"aspect_ratio": "1:1", "reference_images": [{"mime_type": "image/png", "data": "QQ=="}]}),
            ..Default::default()
        };
        let files = g.submit(&http, "k", Kind::TextToImage, &req).unwrap().unwrap_err();
        assert_eq!(files[0].ext, "png");
        assert_eq!(files[0].bytes.as_deref(), Some(png.get_ref().as_slice()));
        let log = http.log.lock().unwrap();
        assert!(log[0].1.ends_with("/v1beta/models/gemini-3.1-flash-image:generateContent"), "{}", log[0].1);
        let body = log[0].2.as_ref().unwrap();
        assert_eq!(body["generationConfig"]["imageConfig"]["aspectRatio"], "1:1");
        assert_eq!(body["contents"][0]["parts"][0]["inlineData"]["data"], "QQ==", "the reference goes first");
        assert_eq!(body["contents"][0]["parts"][1]["text"], "a Baroque head");
        drop(log);

        // The interactions reply shape is read too, and a text-only reply is an error that says why.
        let mut found = Vec::new();
        gemini_images(
            &json!({"steps": [{"content": [{"type": "image", "data": "QQ==", "mime_type": "image/png"}]}]}),
            &mut found,
        );
        assert_eq!(found, vec![("image/png".to_string(), "QQ==".to_string())]);
        let http = MockHttp::default();
        http.on(
            "POST",
            ":generateContent",
            vec![MockHttp::json(200, json!({"candidates": [{"content": {"parts": [{"text": "I can't"}]}}]}))],
        );
        let err = g.submit(&http, "k", Kind::TextToImage, &req).unwrap_err().to_string();
        assert!(err.contains("no image") && err.contains("I can't"), "{err}");
    }
}
