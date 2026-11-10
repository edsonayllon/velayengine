//! Reusable, parametric parts: quality that lives in the project as data the agent writes, not
//! in engine code. A def names a JSON body with parameters:
//!
//! ```json
//! {"def": "column", "doc": "...", "params": {"height": 2.4, "radius": 0.22},
//!  "body": {"type": "cylinder", "radius": "$radius", "height": "$height"}}
//! ```
//!
//! and `{"use": "column", "height": 3}` anywhere in a forge request becomes that body with the
//! parameters filled in (defaults for the rest). In the body, a string that is exactly `"$name"`
//! takes the parameter's value as is (a number, an array, a whole node); any other string with a
//! `$` is arithmetic over numbers (`"$height * 0.5 + 0.1"`: `+ - * /`, parentheses). A `material`
//! on the `use` goes onto the expanded root.
//!
//! Defs come from the built-in library (shipped with the forge), then the project's
//! `forge/lib/<name>.json` (which override built-ins), then a request's own `defs` list. Uses
//! are expanded before the request is hashed, so editing a def re-forges what uses it.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One reusable part.
#[derive(Clone, Debug, PartialEq)]
pub struct Def {
    pub name: String,
    pub doc: String,
    /// Parameter names and their defaults.
    pub params: Map<String, Value>,
    pub body: Value,
    /// Where it came from: `builtin`, a project file, or `request`.
    pub source: String,
}

impl Def {
    /// Reads `{"def", "doc"?, "params"?, "body"}`.
    pub fn from_json(v: &Value, source: &str) -> Result<Def> {
        let name = v.get("def").and_then(Value::as_str).context("a def needs \"def\": its name")?;
        crate::store::check_name(name).with_context(|| format!("def name {name:?}"))?;
        let body = v.get("body").cloned().with_context(|| format!("def {name:?} needs a \"body\""))?;
        let params = match v.get("params") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => bail!("def {name:?}: \"params\" is an object of names to default values"),
        };
        Ok(Def {
            name: name.to_string(),
            doc: v.get("doc").and_then(Value::as_str).unwrap_or("").to_string(),
            params,
            body,
            source: source.to_string(),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({"def": self.name, "doc": self.doc, "params": self.params, "body": self.body})
    }
}

/// The defs a request can use.
#[derive(Clone, Debug, Default)]
pub struct Library {
    pub defs: BTreeMap<String, Def>,
}

/// The library that ships with the forge: one JSON file per def in `crates/velay_forge/lib`.
const BUILTIN: [&str; 5] = [
    include_str!("../lib/column.json"),
    include_str!("../lib/lock.json"),
    include_str!("../lib/curl.json"),
    include_str!("../lib/lid.json"),
    include_str!("../lib/block.json"),
];

/// Where a project keeps its defs.
pub fn project_dir(root: &Path) -> PathBuf {
    root.join("forge/lib")
}

impl Library {
    /// Built-ins, then the project's `forge/lib/*.json` (in name order) over them.
    pub fn load(project_root: Option<&Path>) -> Result<Library> {
        let mut lib = Library::default();
        for text in BUILTIN {
            let v: Value = serde_json::from_str(text).expect("built-in defs are valid JSON");
            let d = Def::from_json(&v, "builtin").expect("built-in defs are valid");
            lib.defs.insert(d.name.clone(), d);
        }
        if let Some(root) = project_root {
            let dir = project_dir(root);
            if let Ok(rd) = std::fs::read_dir(&dir) {
                let mut files: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "json"))
                    .collect();
                files.sort();
                for f in files {
                    let text = std::fs::read_to_string(&f).with_context(|| format!("cannot read {}", f.display()))?;
                    let v: Value =
                        serde_json::from_str(&text).with_context(|| format!("{} is not JSON", f.display()))?;
                    let rel = f.strip_prefix(root).unwrap_or(&f).display().to_string();
                    let d = Def::from_json(&v, &rel)?;
                    lib.defs.insert(d.name.clone(), d);
                }
            }
        }
        Ok(lib)
    }

    /// Adds a request's own `defs` list (they win over the library for this request).
    pub fn with_request(mut self, params: &Value) -> Result<Library> {
        if let Some(list) = params.get("defs") {
            let list = list.as_array().context("\"defs\" is a list of {def, params, body}")?;
            for v in list {
                let d = Def::from_json(v, "request")?;
                self.defs.insert(d.name.clone(), d);
            }
        }
        Ok(self)
    }

    /// `v` with every `{"use": ...}` replaced by its def's body, recursively.
    pub fn expand(&self, v: &Value) -> Result<Value> {
        self.expand_at(v, &mut Vec::new())
    }

    fn expand_at(&self, v: &Value, stack: &mut Vec<String>) -> Result<Value> {
        match v {
            Value::Array(a) => Ok(Value::Array(a.iter().map(|x| self.expand_at(x, stack)).collect::<Result<_>>()?)),
            Value::Object(o) => {
                let Some(name) = o.get("use") else {
                    let mut out = Map::new();
                    for (k, x) in o {
                        // A request's own defs are definitions, not geometry: left as written.
                        out.insert(k.clone(), if k == "defs" { x.clone() } else { self.expand_at(x, stack)? });
                    }
                    return Ok(Value::Object(out));
                };
                let name = name.as_str().context("\"use\" names a def (a string)")?;
                let def = self.defs.get(name).with_context(|| {
                    format!("no def {name:?}; defs: {}", self.defs.keys().cloned().collect::<Vec<_>>().join(", "))
                })?;
                if stack.iter().any(|s| s == name) {
                    bail!("def {name:?} uses itself ({} -> {name})", stack.join(" -> "));
                }
                if stack.len() >= 16 {
                    bail!("defs nest deeper than 16 levels ({})", stack.join(" -> "));
                }
                let mut args = def.params.clone();
                let mut material = None;
                for (k, x) in o {
                    match k.as_str() {
                        "use" => {}
                        "material" => material = Some(self.expand_at(x, stack)?),
                        _ if def.params.contains_key(k) => {
                            args.insert(k.clone(), self.expand_at(x, stack)?);
                        }
                        _ => bail!(
                            "def {name:?} has no parameter {k:?}; its parameters: {}",
                            if def.params.is_empty() {
                                "none".into()
                            } else {
                                def.params.keys().cloned().collect::<Vec<_>>().join(", ")
                            }
                        ),
                    }
                }
                let body = substitute(&def.body, &args).with_context(|| format!("in def {name:?}"))?;
                stack.push(name.to_string());
                let mut out = self.expand_at(&body, stack)?;
                stack.pop();
                if let (Some(m), Some(obj)) = (material, out.as_object_mut()) {
                    obj.insert("material".into(), m);
                }
                Ok(out)
            }
            _ => Ok(v.clone()),
        }
    }
}

/// Fills `$name` references in `body` from `args`.
fn substitute(body: &Value, args: &Map<String, Value>) -> Result<Value> {
    Ok(match body {
        Value::String(s) if s.contains('$') => {
            if let Some(name) = s.strip_prefix('$').filter(|n| n.chars().all(|c| c.is_alphanumeric() || c == '_')) {
                return args.get(name).cloned().with_context(|| format!("unknown parameter ${name}"));
            }
            let x = Expr { s: s.as_bytes(), i: 0, args }.parse().with_context(|| format!("in {s:?}"))?;
            json!(x)
        }
        Value::Array(a) => Value::Array(a.iter().map(|x| substitute(x, args)).collect::<Result<_>>()?),
        Value::Object(o) => {
            let mut out = Map::new();
            for (k, x) in o {
                out.insert(k.clone(), substitute(x, args)?);
            }
            Value::Object(out)
        }
        _ => body.clone(),
    })
}

/// A tiny arithmetic parser: numbers, `$name`, `+ - * /`, unary minus, parentheses.
struct Expr<'a> {
    s: &'a [u8],
    i: usize,
    args: &'a Map<String, Value>,
}

impl Expr<'_> {
    fn parse(mut self) -> Result<f64> {
        let v = self.sum()?;
        self.ws();
        if self.i < self.s.len() {
            bail!("unexpected {:?} at {}", self.s[self.i] as char, self.i);
        }
        Ok(v)
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }
    fn sum(&mut self) -> Result<f64> {
        let mut v = self.product()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            let r = self.product()?;
            v = if op == b'+' { v + r } else { v - r };
        }
        Ok(v)
    }
    fn product(&mut self) -> Result<f64> {
        let mut v = self.unary()?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.i += 1;
            let r = self.unary()?;
            if op == b'/' && r == 0.0 {
                bail!("division by zero");
            }
            v = if op == b'*' { v * r } else { v / r };
        }
        Ok(v)
    }
    fn unary(&mut self) -> Result<f64> {
        match self.peek() {
            Some(b'-') => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some(b'(') => {
                self.i += 1;
                let v = self.sum()?;
                if self.peek() != Some(b')') {
                    bail!("missing ')'");
                }
                self.i += 1;
                Ok(v)
            }
            Some(b'$') => {
                self.i += 1;
                let start = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
                let v = self.args.get(name).with_context(|| format!("unknown parameter ${name}"))?;
                v.as_f64().with_context(|| format!("${name} is {v}, not a number, so it can't be used in arithmetic"))
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.i;
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_digit() || matches!(self.s[self.i], b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
                t.parse::<f64>().with_context(|| format!("bad number {t:?}"))
            }
            Some(c) => bail!("unexpected {:?}", c as char),
            None => bail!("expression ends early"),
        }
    }
}

/// Saves (or with `delete: true`, removes) a project def: `forge/lib/<name>.json`. The body is
/// checked by expanding a use with every default first, so a broken def is refused, not saved.
pub fn save(root: &Path, params: &Value) -> Result<Value> {
    let name = params.get("def").and_then(Value::as_str).context("forge.def needs \"def\": the def's name")?;
    crate::store::check_name(name)?;
    let path = project_dir(root).join(format!("{name}.json"));
    if params.get("delete").and_then(Value::as_bool) == Some(true) {
        let existed = std::fs::remove_file(&path).is_ok();
        return Ok(json!({"def": name, "deleted": existed}));
    }
    let def = Def::from_json(params, "project")?;
    let mut lib = Library::load(Some(root))?;
    lib.defs.insert(def.name.clone(), def.clone());
    let expanded = lib.expand(&json!({"use": name})).context("the def does not expand with its defaults")?;
    if expanded.get("type").is_some() {
        let node: crate::sdf::Node = serde_json::from_value(expanded.clone())
            .with_context(|| format!("def {name:?} expands to an invalid SDF node"))?;
        crate::sdf::Compiled::new(&node, Default::default())
            .with_context(|| format!("def {name:?} does not compile"))?;
    }
    std::fs::create_dir_all(project_dir(root))?;
    let text = serde_json::to_string_pretty(&def.to_json())?;
    std::fs::write(&path, text + "\n").with_context(|| format!("cannot write {}", path.display()))?;
    Ok(json!({"def": name, "path": format!("forge/lib/{name}.json"), "params": def.params, "expanded": expanded}))
}

/// Every def a request in this project can use, for `forge.defs`.
pub fn list(root: Option<&Path>) -> Result<Value> {
    let lib = Library::load(root)?;
    let defs: Vec<Value> = lib
        .defs
        .values()
        .map(|d| json!({"def": d.name, "doc": d.doc, "params": d.params, "source": d.source}))
        .collect();
    Ok(json!({"count": defs.len(), "defs": defs}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lib(defs: Value) -> Library {
        Library::default().with_request(&json!({"defs": defs})).unwrap()
    }

    #[test]
    fn uses_expand_with_defaults_arithmetic_and_material() {
        let l = lib(json!([
            {"def": "post", "params": {"h": 2.0, "r": 0.1},
             "body": {"type": "transform", "translate": [0, "$h / 2", 0], "child": {"type": "cylinder", "radius": "$r", "height": "$h"}}},
            {"def": "pair", "params": {"gap": 1.0}, "body": {"type": "union", "children": [
                {"type": "transform", "translate": ["-$gap * 0.5", 0, 0], "child": {"use": "post"}},
                {"type": "transform", "translate": ["$gap * 0.5", 0, 0], "child": {"use": "post", "h": 3}}]}}
        ]));
        let v = l
            .expand(&json!({"parts": [{"sdf": {"use": "pair", "gap": 2, "material": {"color": [1, 0, 0]}}}]}))
            .unwrap();
        let sdf = &v["parts"][0]["sdf"];
        assert_eq!(sdf["type"], "union");
        assert_eq!(sdf["material"]["color"][0], 1);
        assert_eq!(sdf["children"][0]["translate"][0], -1.0);
        assert_eq!(sdf["children"][0]["child"]["translate"][1], 1.0);
        assert_eq!(sdf["children"][1]["child"]["child"]["height"], 3);
        // It compiles.
        let node: crate::sdf::Node = serde_json::from_value(sdf.clone()).unwrap();
        crate::sdf::Compiled::new(&node, Default::default()).unwrap();
    }

    #[test]
    fn mistakes_explain_themselves() {
        let l = lib(json!([
            {"def": "a", "params": {"x": 1}, "body": {"use": "b"}},
            {"def": "b", "body": {"use": "a"}},
            {"def": "c", "params": {"x": [1, 2]}, "body": {"type": "sphere", "radius": "$x * 2"}}
        ]));
        let e = |v: Value| format!("{:#}", l.expand(&v).unwrap_err());
        assert!(e(json!({"use": "a"})).contains("uses itself"));
        assert!(e(json!({"use": "nope"})).contains("no def \"nope\""));
        assert!(e(json!({"use": "a", "y": 2})).contains("has no parameter \"y\"; its parameters: x"));
        assert!(e(json!({"use": "c"})).contains("not a number"));
    }

    #[test]
    fn builtins_compile_and_project_defs_override_them() {
        let lib = Library::load(None).unwrap();
        for (name, d) in &lib.defs {
            let v = lib.expand(&json!({"use": name})).unwrap();
            let node: crate::sdf::Node = serde_json::from_value(v).unwrap_or_else(|e| panic!("{name}: {e}"));
            crate::sdf::Compiled::new(&node, Default::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!d.doc.is_empty(), "{name} documents itself");
        }
        let root = std::env::temp_dir().join(format!("velay_defs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let saved = save(
            &root,
            &json!({"def": "column", "doc": "mine", "params": {"r": 0.3}, "body": {"type": "sphere", "radius": "$r"}}),
        )
        .unwrap();
        assert_eq!(saved["expanded"]["radius"], 0.3);
        let lib = Library::load(Some(&root)).unwrap();
        assert_eq!(lib.defs["column"].doc, "mine");
        assert!(save(&root, &json!({"def": "bad", "body": {"type": "sphere", "radius": -1}})).is_err());
        assert!(!root.join("forge/lib/bad.json").exists());
        assert_eq!(save(&root, &json!({"def": "column", "delete": true})).unwrap()["deleted"], true);
    }
}
