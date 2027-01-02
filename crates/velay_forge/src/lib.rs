//! The asset forge: where meshes, characters, textures and sounds are made, inside the engine.
//! Every forge method is an engine extension (`forge.*`), so agents reach it through MCP.
//!
//! Output contract: forged meshes are written as glTF binary files under the project's
//! `assets/forge/` and referenced from `MeshRenderer` as `{"asset": "assets/forge/<name>.glb"}`.

pub mod animator;
pub mod atlas;
pub mod bake;
pub mod clip;
pub mod controls;
pub mod dangle;
pub mod defs;
pub mod face;
pub mod fit;
pub mod generators;
pub mod glb;
pub mod hair;
pub mod humanoid;
pub mod layered;
pub mod layers;
pub mod limbs;
pub mod matching;
pub mod measure;
pub mod mesher;
pub mod model;
pub mod motion;
pub mod noise;
pub mod preview;
pub mod provider;
pub mod retarget;
pub mod rigging;
pub mod sdf;
pub mod splatting;
pub mod store;
pub mod strands;
pub mod texture;
mod tools;
pub mod worn;

pub use animator::{Animator, Expression, HeadLook, add_systems, setup, setup_with_assets};
use anyhow::{Context, Result, bail};
pub use controls::{Aim, BoneControl, BoneControls, ControlNow};
pub use dangle::{BoneSprings, Ragdoll, SpringChain};
pub use layered::{AnimationLayer, AnimationLayers, BlendPoint, BlendSpace, PoseCarry, RootMotion, Warp};
pub use limbs::{Contact, FootPlant, Reach, ReachFor, Touch};
pub use matching::MotionMatch;
use serde_json::{Value, json};
use std::path::Path;
use store::{Entry, Request, Store};
pub use velay_core::MorphWeights;
use velay_core::{EntityRef, ExtContext, Extension, Op, ToolDef};
pub use worn::Worn;

/// The forge extension. Holds the generation providers, the network and metering hooks, and
/// in-flight provider jobs; everything else lives on disk.
pub struct Forge {
    pub providers: Vec<Box<dyn provider::Provider>>,
    pub http: Box<dyn provider::Http>,
    pub meter: Box<dyn provider::Meter>,
    pub keys: provider::Keys,
    jobs: std::collections::BTreeMap<String, provider::Job>,
}

impl Default for Forge {
    fn default() -> Self {
        #[cfg(feature = "providers")]
        let http: Box<dyn provider::Http> = Box::new(provider::UreqHttp::default());
        #[cfg(not(feature = "providers"))]
        let http: Box<dyn provider::Http> = Box::new(provider::NoHttp);
        Forge::with(http, Box::new(provider::FreeMeter), provider::Keys::system())
    }
}

impl Forge {
    /// A forge with a specific network, meter and key source (tests use a mock network; the
    /// platform crate plugs in its credit meter).
    pub fn with(http: Box<dyn provider::Http>, meter: Box<dyn provider::Meter>, keys: provider::Keys) -> Forge {
        Forge { providers: provider::builtin(), http, meter, keys, jobs: Default::default() }
    }

    fn jobs_path(store: &Store) -> std::path::PathBuf {
        store.dir().join("jobs.json")
    }

    fn save_jobs(&self, store: &Store) -> Result<()> {
        std::fs::create_dir_all(store.dir())?;
        std::fs::write(Self::jobs_path(store), serde_json::to_string_pretty(&self.jobs)?)?;
        Ok(())
    }

    fn generate(&mut self, mut ctx: ExtContext<'_>, params: Value) -> Result<Value> {
        use provider::{GenRequest, Kind};
        let store = project(&ctx)?;
        let name = name_of(&params)?;
        let kind: Kind = serde_json::from_value(params.get("kind").cloned().unwrap_or(Value::Null))
            .map_err(|_| anyhow::anyhow!("\"kind\" must be one of {}", Kind::ALL.map(|k| k.as_str()).join(", ")))?;
        let images = local_images(&params, ctx.project_root)?;
        // Paid requests are cached, so the key has to see an edited image, not only its path.
        let mut key = cache_key(&params);
        if !images.is_empty() {
            key["image_contents"] =
                json!(images.iter().map(|i| blake3::hash(&i.bytes).to_hex()[..16].to_string()).collect::<Vec<_>>());
        }
        let references = reference_images(&params, ctx.project_root)?;
        if !references.is_empty() {
            key["reference_contents"] = json!(
                references
                    .iter()
                    .map(|r| blake3::hash(r["data"].as_str().unwrap_or("").as_bytes()).to_hex()[..16].to_string())
                    .collect::<Vec<_>>()
            );
        }
        let req = Request::new("forge.generate", &key);
        if let Some(e) = store.cached(&name, &req.hash) {
            let spawned = spawn(&mut ctx, &params, &e)?;
            let mut r = result(&e, true, spawned);
            r["status"] = json!("done");
            return Ok(r);
        }
        let mut g = GenRequest {
            prompt: params.get("prompt").and_then(Value::as_str).unwrap_or("").to_string(),
            image_url: params.get("image_url").and_then(Value::as_str).map(str::to_string),
            images,
            options: params.get("options").cloned().unwrap_or(json!({})),
        };
        if g.prompt.is_empty() && g.image_url.is_none() && g.images.is_empty() {
            bail!("forge.generate needs a \"prompt\", an \"image_path\" or an \"image_url\"");
        }
        if !references.is_empty()
            && let Some(o) = g.options.as_object_mut()
        {
            o.insert("reference_images".into(), Value::Array(references));
        }
        let wanted = params.get("provider").and_then(Value::as_str);
        let candidates: Vec<usize> = (0..self.providers.len())
            .filter(|&i| {
                let p = &self.providers[i];
                p.kinds().contains(&kind) && wanted.map_or(p.ready(), |w| p.name() == w)
            })
            .collect();
        if candidates.is_empty() {
            let have: Vec<String> = self
                .providers
                .iter()
                .map(|p| {
                    format!("{} ({})", p.name(), p.kinds().iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", "))
                })
                .collect();
            bail!("no provider {} does {}; available: {}", wanted.unwrap_or(""), kind.as_str(), have.join("; "));
        }
        let Some((pi, key)) = candidates
            .iter()
            .find_map(|&i| self.keys.get(self.providers[i].name(), self.providers[i].key_env()).map(|k| (i, k)))
        else {
            let how: Vec<String> = candidates
                .iter()
                .map(|&i| {
                    format!(
                        "set {} or call platform_set_key {{provider: \"{}\", key}}",
                        self.providers[i].key_env(),
                        self.providers[i].name()
                    )
                })
                .collect();
            bail!("no API key for {}: {}", kind.as_str(), how.join(", or "));
        };
        let pname = self.providers[pi].name();
        self.meter.authorize(pname, kind)?;
        let submitted = self.providers[pi].submit(self.http.as_ref(), &key, kind, &g)?;
        let id = format!("{pname}-{}-{}", &req.hash[..8], self.jobs.len() + 1);
        let mut job = provider::Job {
            id: id.clone(),
            provider: pname.to_string(),
            kind,
            name: name.clone(),
            provider_job: String::new(),
            status: "pending".into(),
            progress: 0.0,
            params: params.clone(),
            request_hash: req.hash.clone(),
            result: None,
            error: None,
        };
        match submitted {
            Ok(remote) => {
                job.provider_job = remote;
                self.jobs.insert(id.clone(), job);
                self.save_jobs(&store)?;
                Ok(json!({
                    "job_id": id,
                    "status": "pending",
                    "provider": pname,
                    "next": format!("call forge.job_status {{\"job_id\": \"{id}\"}} every few seconds until status is done")
                }))
            }
            Err(files) => {
                self.meter.record(pname, kind, &id);
                let r = self.finish(&mut ctx, &store, &mut job, files)?;
                self.jobs.insert(id, job);
                self.save_jobs(&store)?;
                Ok(r)
            }
        }
    }

    /// Downloads a finished job's files into the store and spawns the main one if asked.
    fn finish(
        &self,
        ctx: &mut ExtContext<'_>,
        store: &Store,
        job: &mut provider::Job,
        files: Vec<provider::OutFile>,
    ) -> Result<Value> {
        let req =
            Request { method: "forge.generate".into(), params: job.params.clone(), hash: job.request_hash.clone() };
        let mut written = Vec::new();
        for f in files {
            let bytes = match (f.bytes, &f.url) {
                (Some(b), _) => b,
                (None, Some(url)) => {
                    let res = self.http.request("GET", url, &[], None)?;
                    if !(200..300).contains(&res.status) {
                        bail!("downloading {url} failed with HTTP {}", res.status);
                    }
                    res.body
                }
                (None, None) => continue,
            };
            let info = json!({"provider": job.provider, "kind": job.kind, "source_url": f.url, "bytes": bytes.len()});
            // Only the main file carries the request hash, so a repeat request finds it.
            let r = if f.suffix.is_empty() {
                req.clone()
            } else {
                Request { hash: format!("{}{}", req.hash, f.suffix), ..req.clone() }
            };
            written.push(store.put(&format!("{}{}", job.name, f.suffix), &f.ext, &bytes, &r, info)?);
        }
        let main = written.first().context("the provider returned no files")?.clone();
        let spawned = if main.path.ends_with(".glb") { spawn(ctx, &job.params, &main)? } else { None };
        let mut r = result(&main, false, spawned);
        r["status"] = json!("done");
        r["job_id"] = json!(job.id);
        r["files"] = json!(written.iter().map(|e| e.path.clone()).collect::<Vec<_>>());
        job.status = "done".into();
        job.progress = 1.0;
        job.result = Some(r.clone());
        Ok(r)
    }

    fn job_status(&mut self, mut ctx: ExtContext<'_>, params: Value) -> Result<Value> {
        let store = project(&ctx)?;
        if self.jobs.is_empty()
            && let Ok(text) = std::fs::read_to_string(Self::jobs_path(&store))
        {
            self.jobs = serde_json::from_str(&text).unwrap_or_default();
        }
        let Some(id) = params.get("job_id").and_then(Value::as_str) else {
            let list: Vec<Value> = self.jobs.values().map(|j| json!({"job_id": j.id, "name": j.name, "kind": j.kind, "status": j.status, "progress": j.progress})).collect();
            return Ok(json!({"jobs": list}));
        };
        let mut job =
            self.jobs.get(id).cloned().with_context(|| format!("no job {id:?}; forge.job_status {{}} lists jobs"))?;
        match job.status.as_str() {
            "done" => return Ok(job.result.clone().unwrap_or(json!({"status": "done"}))),
            "failed" => return Ok(json!({"job_id": id, "status": "failed", "error": job.error})),
            _ => {}
        }
        let p =
            self.providers.iter().position(|p| p.name() == job.provider).context("the job's provider is not loaded")?;
        let key = self
            .keys
            .get(self.providers[p].name(), self.providers[p].key_env())
            .with_context(|| format!("the {} key went missing", job.provider))?;
        let state = self.providers[p].poll(self.http.as_ref(), &key, job.kind, &job.provider_job)?;
        let out = match state {
            provider::JobState::Pending { progress } => {
                job.progress = progress;
                json!({"job_id": id, "status": "pending", "progress": progress})
            }
            provider::JobState::Failed(msg) => {
                job.status = "failed".into();
                job.error = Some(msg.clone());
                json!({"job_id": id, "status": "failed", "error": msg})
            }
            provider::JobState::Done(files) => {
                self.meter.record(&job.provider, job.kind, id);
                self.finish(&mut ctx, &store, &mut job, files)?
            }
        };
        self.jobs.insert(id.to_string(), job);
        self.save_jobs(&store)?;
        Ok(out)
    }
}

impl Extension for Forge {
    fn namespace(&self) -> &str {
        "forge"
    }

    fn tools(&self) -> Vec<ToolDef> {
        tools::tools()
    }

    fn call(&mut self, ctx: ExtContext<'_>, method: &str, params: Value) -> Result<Value> {
        let verb = method.strip_prefix("forge.").unwrap_or(method);
        match verb {
            "model" => {
                // Uses expand before hashing: editing a def re-forges what uses it.
                let lib = defs::Library::load(ctx.project_root)?.with_request(&params)?;
                let params = lib.expand(&params)?;
                forge_asset(ctx, "forge.model", params, |p, root| {
                    let mp: model::ModelParams = serde_json::from_value(p.clone()).context("bad forge.model params")?;
                    model::build(&mp, root)
                })
            }
            "def" => {
                let root =
                    ctx.project_root.context("forge.def saves into the project's forge/lib; open a project first")?;
                defs::save(root, &params)
            }
            "defs" => defs::list(ctx.project_root),
            "fit" => fit::fit(&params, ctx.project_root),
            "humanoid" => forge_asset(ctx, "forge.humanoid", params, |p, root| {
                let hp: humanoid::HumanoidParams =
                    serde_json::from_value(p.clone()).context("bad forge.humanoid params")?;
                humanoid::build(&hp, root)
            }),
            "rig" => {
                // The source's bytes are part of the cache key, so a regenerated model re-rigs.
                let mut params = params;
                if let (Some(root), Some(src)) = (ctx.project_root, params.get("source").and_then(Value::as_str))
                    && let Ok(bytes) = std::fs::read(root.join(src))
                {
                    params["source_hash"] = json!(blake3::hash(&bytes).to_hex()[..16].to_string());
                }
                forge_asset(ctx, "forge.rig", params, rigging::build)
            }
            "strands" => {
                // A source made again is another source.
                let mut params = params;
                if let (Some(s), Some(r)) = (params.get("source").and_then(Value::as_str), ctx.project_root)
                    && let Ok(bytes) = std::fs::read(r.join(s))
                {
                    params["source_hash"] = json!(blake3::hash(&bytes).to_hex().to_string());
                }
                forge_asset(ctx, "forge.strands", params, |p, root| {
                    let p: strands::StrandParams =
                        serde_json::from_value(p.clone()).context("forge.strands parameters")?;
                    strands::build(&p, root)
                })
            }
            "splat_from_mesh" => forge_splat(ctx, params),
            "texture" => forge_texture(ctx, params),
            "portrait_check" => humanoid::portrait_check(&params, ctx.project_root),
            "list" => list(ctx, params),
            "generate" => self.generate(ctx, params),
            "job_status" => self.job_status(ctx, params),
            _ => bail!("unknown forge method {method:?}; engine.tools lists the forge.* methods"),
        }
    }
}

fn project(ctx: &ExtContext<'_>) -> Result<Store> {
    let root = ctx
        .project_root
        .context("forge methods write into a project's assets/forge; open or create one first (velay new <dir>)")?;
    Ok(Store::new(root))
}

fn name_of(params: &Value) -> Result<String> {
    let name = params.get("name").and_then(Value::as_str).context("missing \"name\" (the output file name)")?;
    store::check_name(name)?;
    Ok(name.to_string())
}

/// Reads `image_path` / `image_paths` (project paths) for `forge.generate`.
fn local_images(params: &Value, root: Option<&Path>) -> Result<Vec<provider::ImageInput>> {
    let mut paths: Vec<&str> = params.get("image_path").and_then(Value::as_str).into_iter().collect();
    if let Some(list) = params.get("image_paths").and_then(Value::as_array) {
        for p in list {
            paths.push(p.as_str().context("image_paths is a list of project paths")?);
        }
    }
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let root = root.context("image_path is a project path; open a project first")?;
    paths
        .into_iter()
        .map(|path| {
            let bytes = std::fs::read(root.join(path)).with_context(|| format!("no image at {path:?}"))?;
            let ext = match image::guess_format(&bytes) {
                Ok(image::ImageFormat::Png) => "png",
                Ok(image::ImageFormat::Jpeg) => "jpg",
                Ok(image::ImageFormat::WebP) => "webp",
                _ => bail!("the image {path:?} must be a PNG, JPEG or WebP"),
            };
            Ok(provider::ImageInput { ext: ext.into(), bytes })
        })
        .collect()
}

/// The request's `reference_images` (project paths) as `{mime_type, data: base64}`: they travel to
/// the provider inline, so a new image can be made to resemble an existing one (a second character
/// from the first one's face, a costume from a sketch).
fn reference_images(params: &Value, root: Option<&Path>) -> Result<Vec<Value>> {
    use base64::Engine as _;
    let Some(refs) = params.get("reference_images").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let root = root.context("reference_images are project paths; open a project first")?;
    refs.iter()
        .map(|r| {
            let path = r.as_str().context("reference_images is a list of project paths")?;
            let bytes = std::fs::read(root.join(path)).with_context(|| format!("no reference image at {path:?}"))?;
            let mime = match image::guess_format(&bytes) {
                Ok(image::ImageFormat::Png) => "image/png",
                Ok(image::ImageFormat::Jpeg) => "image/jpeg",
                _ => bail!("reference image {path:?} must be a PNG or JPEG"),
            };
            Ok(json!({"mime_type": mime, "data": base64::engine::general_purpose::STANDARD.encode(&bytes)}))
        })
        .collect()
}

/// Params with the keys that don't change the output removed, for cache hashing.
fn cache_key(params: &Value) -> Value {
    let mut p = params.clone();
    if let Some(o) = p.as_object_mut() {
        o.remove("spawn");
        o.remove("preview");
    }
    p
}

/// The shared path for every GLB-producing method: cache lookup, build, write, spawn.
fn forge_asset(
    mut ctx: ExtContext<'_>,
    method: &str,
    params: Value,
    build: impl FnOnce(&Value, Option<&Path>) -> Result<glb::Asset>,
) -> Result<Value> {
    let store = project(&ctx)?;
    let name = name_of(&params)?;
    let req = Request::new(method, &cache_key(&params));
    let (entry, cached) = match store.cached(&name, &req.hash) {
        Some(e) => (e, true),
        None => {
            let mut asset = build(&params, ctx.project_root)?;
            asset.name = name.clone();
            let bytes = glb::write_glb(&asset)?;
            (store.put(&name, "glb", &bytes, &req, model::info(&asset))?, false)
        }
    };
    let spawned = spawn(&mut ctx, &params, &entry)?;
    Ok(result(&entry, cached, spawned))
}

fn result(e: &Entry, cached: bool, spawned: Option<String>) -> Value {
    let mut v = json!({
        "name": e.name,
        "path": e.path,
        "cached": cached,
        "content_hash": e.content_hash,
        "mesh_renderer": {"mesh": {"asset": e.path}},
        "info": e.info,
    });
    if let Some(s) = spawned {
        v["spawned"] = json!(s);
    }
    // Surface problems at the top level, where an agent reading the result will see them.
    if let Some(w) = e.info.get("warnings").filter(|w| w.as_array().is_some_and(|a| !a.is_empty())) {
        v["warnings"] = w.clone();
    }
    v
}

/// Places the asset in the world when the caller passed `spawn: {name, transform}`.
fn spawn(ctx: &mut ExtContext<'_>, params: &Value, e: &Entry) -> Result<Option<String>> {
    let Some(sp) = params.get("spawn").filter(|v| !v.is_null()) else { return Ok(None) };
    let ename = sp.get("name").and_then(Value::as_str).context("spawn needs a \"name\" for the entity")?.to_string();
    let mesh = json!({"mesh": {"asset": e.path}});
    let mut extra: Vec<(String, Value)> = Vec::new();
    if let Some(t) = sp.get("transform") {
        extra.push(("Transform".into(), t.clone()));
    }
    if e.method == "forge.humanoid" {
        // Characters come with their animation state, idling until the game says otherwise.
        extra.push(("Animator".into(), json!({"clip": "idle"})));
    }
    if e.method == "forge.strands" {
        extra.push(("MeshRenderer".into(), json!({"surface": {"anisotropy": 0.8, "translucent": [0.05, 0.03, 0.02]}})));
        extra.push(("BoneSprings".into(), json!({"chains": e.info["chains"]})));
        if let Some(w) = sp.get("worn_by").and_then(Value::as_str) {
            let by = ctx.trunk.world.find(w).with_context(|| format!("no entity {w:?} to wear it"))?;
            extra.push(("Parent".into(), json!({"entity": by.0})));
            extra.push(("Worn".into(), json!({})));
        }
    }
    let ops = if ctx.trunk.world.find(&ename).is_some() {
        let r = EntityRef::Name(ename.clone());
        let mut ops = vec![Op::Patch { entity: r.clone(), component: "MeshRenderer".into(), value: mesh }];
        for (c, v) in extra {
            ops.push(Op::Patch { entity: r.clone(), component: c, value: v });
        }
        ops
    } else {
        let mut components = std::collections::BTreeMap::new();
        components.insert("MeshRenderer".to_string(), mesh);
        for (c, v) in extra {
            match components.get_mut(&c).and_then(Value::as_object_mut) {
                Some(has) => has.extend(v.as_object().cloned().unwrap_or_default()),
                None => _ = components.insert(c, v),
            }
        }
        vec![Op::Spawn { id: None, name: Some(ename.clone()), components }]
    };
    ctx.trunk.commit("forge", &ops).map_err(|err| anyhow::anyhow!("could not spawn {ename:?}: {err:#}"))?;
    Ok(Some(ename))
}

fn forge_texture(ctx: ExtContext<'_>, params: Value) -> Result<Value> {
    let store = project(&ctx)?;
    let name = name_of(&params)?;
    let req = Request::new("forge.texture", &params);
    let (entry, cached) = match store.cached(&name, &req.hash) {
        Some(e) => (e, true),
        None => {
            let mut p = params.clone();
            p.as_object_mut().map(|o| o.remove("name"));
            let tp: texture::TextureParams = serde_json::from_value(p).context("bad forge.texture params")?;
            let png = texture::paint_png(&tp)?;
            let info = json!({"size": tp.size.clamp(16, 2048)});
            (store.put(&name, "png", &png, &req, info)?, false)
        }
    };
    Ok(json!({
        "name": entry.name,
        "path": entry.path,
        "cached": cached,
        "material": {"texture": entry.path},
        "info": entry.info,
    }))
}

/// `forge.splat_from_mesh`: a mesh baked into a `.ply` splat cloud, cached like every forge asset
/// (the source's bytes are part of the key).
fn forge_splat(ctx: ExtContext<'_>, params: Value) -> Result<Value> {
    let store = project(&ctx)?;
    let name = name_of(&params)?;
    let mut key = params.clone();
    if let (Some(root), Some(src)) = (ctx.project_root, params.get("source").and_then(Value::as_str))
        && let Ok(bytes) = std::fs::read(root.join(src))
    {
        key["source_hash"] = json!(blake3::hash(&bytes).to_hex()[..16].to_string());
    }
    let req = Request::new("forge.splat_from_mesh", &cache_key(&key));
    let (entry, cached) = match store.cached(&name, &req.hash) {
        Some(e) => (e, true),
        None => {
            let (ply, info) = splatting::bake(&params, ctx.project_root)?;
            (store.put(&name, "ply", &ply, &req, info)?, false)
        }
    };
    Ok(json!({
        "name": entry.name,
        "path": entry.path,
        "cached": cached,
        "splat": {"asset": entry.path},
        "info": entry.info,
    }))
}

fn list(ctx: ExtContext<'_>, params: Value) -> Result<Value> {
    let store = project(&ctx)?;
    let only = params.get("method").and_then(Value::as_str);
    let entries: Vec<Value> = store
        .manifest()
        .into_values()
        .filter(|e| only.is_none_or(|m| e.method == m))
        .map(|e| json!({"name": e.name, "method": e.method, "path": e.path, "params": e.params, "info": e.info, "content_hash": e.content_hash}))
        .collect();
    Ok(json!({"count": entries.len(), "assets": entries}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::{OpLog, World};

    pub(crate) fn temp_project(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("velay_forge_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn uses_of_a_project_def_reforge_when_it_changes() {
        let root = temp_project("defs");
        let mut log = OpLog::new(World::new());
        let mut f = Forge::default();
        let mut call =
            |f: &mut Forge, m: &str, p: Value| f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, m, p);
        call(
            &mut f,
            "forge.def",
            json!({"def": "post", "params": {"h": 1.0}, "body": {"type": "box", "size": [0.1, "$h", 0.1]}}),
        )
        .unwrap();
        let req = json!({"name": "fence", "resolution": 64, "preview": false,
            "sdf": {"type": "union", "children": [{"use": "post"}, {"type": "transform", "translate": [0.5, 0, 0], "child": {"use": "post", "h": 0.5}}]}});
        let a = call(&mut f, "forge.model", req.clone()).unwrap();
        assert_eq!(a["cached"], false);
        assert!((a["info"]["bounds"]["max"][1].as_f64().unwrap() - 0.5).abs() < 0.05, "{}", a["info"]);
        assert_eq!(call(&mut f, "forge.model", req.clone()).unwrap()["cached"], true);
        // The same request after the def changes is a different asset.
        call(
            &mut f,
            "forge.def",
            json!({"def": "post", "params": {"h": 2.0}, "body": {"type": "box", "size": [0.1, "$h", 0.1]}}),
        )
        .unwrap();
        let b = call(&mut f, "forge.model", req).unwrap();
        assert_eq!(b["cached"], false);
        assert!((b["info"]["bounds"]["max"][1].as_f64().unwrap() - 1.0).abs() < 0.05, "{}", b["info"]);
        let list = call(&mut f, "forge.defs", json!({})).unwrap();
        let names: Vec<&str> = list["defs"].as_array().unwrap().iter().map(|d| d["def"].as_str().unwrap()).collect();
        assert!(names.contains(&"post") && names.contains(&"column"), "{names:?}");
    }

    #[test]
    fn model_texture_list_and_spawn() {
        let root = temp_project("ext");
        let mut log = OpLog::new(World::new());
        let mut f = Forge::default();
        let params = json!({
            "name": "pillar",
            "resolution": 32,
            "sdf": {"type": "round_box", "size": [0.4, 2.0, 0.4], "radius": 0.05},
            "spawn": {"name": "pillar_1", "transform": {"translation": [1, 1, 0]}}
        });
        let r =
            f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.model", params.clone()).unwrap();
        assert_eq!(r["path"], "assets/forge/pillar.glb");
        assert_eq!(r["cached"], false);
        assert!(root.join("assets/forge/pillar.glb").is_file());
        let e = log.world.find("pillar_1").unwrap();
        assert_eq!(log.world.get_json(e, "MeshRenderer").unwrap()["mesh"]["asset"], "assets/forge/pillar.glb");

        // Same request: reused; spawn again patches the same entity.
        let r2 = f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.model", params).unwrap();
        assert_eq!(r2["cached"], true);
        assert_eq!(log.world.entity_count(), 1);

        let t = f
            .call(
                ExtContext { project_root: Some(&root), trunk: &mut log },
                "forge.texture",
                json!({"name": "stone", "size": 32}),
            )
            .unwrap();
        assert_eq!(t["material"]["texture"], "assets/forge/stone.png");

        let l = f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.list", json!({})).unwrap();
        assert_eq!(l["count"], 2);
        assert_eq!(l["assets"][0]["params"]["resolution"], 32);

        let err = f.call(ExtContext { project_root: None, trunk: &mut log }, "forge.list", json!({})).unwrap_err();
        assert!(err.to_string().contains("project"));
        let _ = std::fs::remove_dir_all(root);
    }

    fn mock_forge(keys: &[(&str, &str)]) -> (Forge, provider::mock::MockHttp) {
        let http = provider::mock::MockHttp::default();
        let k = provider::Keys {
            overrides: keys.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            system: false,
        };
        (Forge::with(Box::new(http.clone()), Box::new(provider::FreeMeter), k), http)
    }

    #[test]
    fn generate_without_keys_says_how_to_add_one() {
        let root = temp_project("nokey");
        let mut log = OpLog::new(World::new());
        let (mut f, http) = mock_forge(&[]);
        let err = f
            .call(
                ExtContext { project_root: Some(&root), trunk: &mut log },
                "forge.generate",
                json!({"name": "lion", "kind": "text_to_mesh", "prompt": "a lion"}),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("MESHY_API_KEY") && err.contains("TRIPO_API_KEY") && err.contains("platform_set_key"),
            "{err}"
        );
        assert_eq!(http.calls(), 0);
        let _ = std::fs::remove_dir_all(root);
    }

    /// A key that serves for every worker of ours doesn't send pictures to a worker that isn't deployed.
    #[test]
    fn pictures_come_from_our_worker_once_it_has_an_address() {
        use provider::mock::MockHttp;
        let root = temp_project("image_worker");
        let mut log = OpLog::new(World::new());
        let (mut f, http) = mock_forge(&[("image", "k"), ("google", "g")]);
        http.on("POST", "http://worker/v1/text_to_image", vec![MockHttp::json(200, json!({"job_id": "j1"}))]);
        http.on("POST", ":generateContent", vec![MockHttp::json(500, json!({}))]);
        let params = json!({"name": "lamp", "kind": "text_to_image", "prompt": "a brass lamp"});
        for (base, picked) in [("", "generateContent"), ("http://worker", "http://worker/")] {
            f.providers = vec![
                Box::new(provider::ImageWorker { base: Some(base.into()) }),
                Box::new(provider::Google { base: "http://google".into() }),
            ];
            let _ = f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.generate", params.clone());
            assert!(http.log.lock().unwrap().last().unwrap().1.contains(picked));
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_edited_reference_picture_is_drawn_again() {
        use provider::mock::MockHttp;
        let root = temp_project("references");
        let mut log = OpLog::new(World::new());
        let (mut f, http) = mock_forge(&[("image", "k")]);
        f.providers = vec![Box::new(provider::ImageWorker { base: Some("http://worker".into()) })];
        http.on("GET", "/image.png", vec![MockHttp::bytes("image/png", b"png")]);
        http.on("GET", "/v1/jobs/j1", vec![MockHttp::json(200, json!({"status": "done"}))]);
        http.on("POST", "/v1/text_to_image", vec![MockHttp::json(200, json!({"job_id": "j1"}))]);
        let params =
            json!({"name": "hero", "kind": "text_to_image", "prompt": "from behind", "reference_images": ["ref.png"]});
        let mut ask = |method: &str, p: Value| {
            f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, method, p).unwrap()
        };
        let draw =
            |shade| image::RgbImage::from_pixel(2, 2, image::Rgb([shade; 3])).save(root.join("ref.png")).unwrap();
        draw(10);
        let id = ask("forge.generate", params.clone())["job_id"].clone();
        let done = ask("forge.job_status", json!({"job_id": id}));
        assert!(!done.to_string().contains("http://worker"), "{done}");
        assert_eq!(ask("forge.generate", params.clone())["cached"], true);
        draw(200);
        assert_eq!(ask("forge.generate", params)["status"], "pending");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn meshy_job_polls_downloads_spawns_and_caches() {
        use provider::mock::MockHttp;
        let root = temp_project("meshy");
        let mut log = OpLog::new(World::new());
        let (mut f, http) = mock_forge(&[("meshy", "k")]);
        http.on("POST", "/openapi/v2/text-to-3d", vec![MockHttp::json(202, json!({"result": "task-1"}))]);
        http.on(
            "GET",
            "/openapi/v2/text-to-3d/task-1",
            vec![
                MockHttp::json(200, json!({"status": "IN_PROGRESS", "progress": 40})),
                MockHttp::json(
                    200,
                    json!({"status": "SUCCEEDED", "model_urls": {"glb": "https://files.test/lion.glb?sig=1"}}),
                ),
            ],
        );
        let glb = glb::write_glb(&glb::Asset {
            name: "x".into(),
            parts: vec![glb::Part { mesh: velay_core::mesh::cube(glam::Vec3::ONE), ..Default::default() }],
            ..Default::default()
        })
        .unwrap();
        http.on("GET", "files.test/lion.glb", vec![MockHttp::bytes("model/gltf-binary", &glb)]);
        let params =
            json!({"name": "lion", "kind": "text_to_mesh", "prompt": "a maned lion", "spawn": {"name": "lion_1"}});
        let r = f
            .call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.generate", params.clone())
            .unwrap();
        assert_eq!(r["status"], "pending");
        let id = r["job_id"].as_str().unwrap().to_string();
        let s1 = f
            .call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.job_status", json!({"job_id": id}))
            .unwrap();
        assert_eq!(s1["status"], "pending");
        assert!((s1["progress"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        let s2 = f
            .call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.job_status", json!({"job_id": id}))
            .unwrap();
        assert_eq!(s2["status"], "done");
        assert_eq!(s2["path"], "assets/forge/lion.glb");
        assert_eq!(std::fs::read(root.join("assets/forge/lion.glb")).unwrap(), glb);
        assert!(log.world.find("lion_1").is_some());
        // The same request again is served from the cache with no network traffic.
        let calls = http.calls();
        let again =
            f.call(ExtContext { project_root: Some(&root), trunk: &mut log }, "forge.generate", params).unwrap();
        assert_eq!(again["cached"], true);
        assert_eq!(http.calls(), calls);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn elevenlabs_sfx_is_synchronous() {
        use provider::mock::MockHttp;
        let root = temp_project("sfx");
        let mut log = OpLog::new(World::new());
        let (mut f, http) = mock_forge(&[("elevenlabs", "k")]);
        http.on("POST", "/v1/sound-generation", vec![MockHttp::bytes("audio/mpeg", b"ID3fake")]);
        let r = f
            .call(
                ExtContext { project_root: Some(&root), trunk: &mut log },
                "forge.generate",
                json!({"name": "wind", "kind": "text_to_sfx", "prompt": "warm wind through cedar", "options": {"duration_seconds": 4}}),
            )
            .unwrap();
        assert_eq!(r["status"], "done");
        assert_eq!(r["path"], "assets/forge/wind.mp3");
        let sent = http.log.lock().unwrap()[0].2.clone().unwrap();
        assert_eq!(sent["duration_seconds"], 4);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn every_tool_has_an_object_schema_and_example() {
        for t in Forge::default().tools() {
            assert!(t.name.starts_with("forge."));
            assert_eq!(t.input_schema["type"], "object", "{}", t.name);
            assert!(t.description.contains("Example"), "{} has no example", t.name);
        }
    }
}
