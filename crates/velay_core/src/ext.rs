//! Extensions add engine methods (and therefore MCP tools) without touching the server or MCP
//! crates. The forge, for example, is an extension providing every `forge.*` method.

use crate::oplog::OpLog;
use serde_json::Value;
use std::path::Path;

/// One callable method, described for agents. `name` is `namespace.verb`.
#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    /// JSON schema of the params object.
    pub input_schema: Value,
}

impl ToolDef {
    pub fn new(name: &str, description: &str, input_schema: Value) -> ToolDef {
        ToolDef { name: name.into(), description: description.into(), input_schema }
    }
}

/// What an extension may touch during a call. Ops committed to `trunk` are persisted by the
/// server afterwards like any other commit.
pub struct ExtContext<'a> {
    pub project_root: Option<&'a Path>,
    pub trunk: &'a mut OpLog,
}

pub trait Extension: Send {
    /// The method namespace this extension owns, e.g. `"forge"`.
    fn namespace(&self) -> &str;
    fn tools(&self) -> Vec<ToolDef>;
    fn call(&mut self, ctx: ExtContext<'_>, method: &str, params: Value) -> anyhow::Result<Value>;
}
