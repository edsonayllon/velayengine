use crate::storage::{AnyStorage, SparseSet};
use serde::{Serialize, de::DeserializeOwned};

/// A registered, typed component.
///
/// `NAME` is the component's name in ops, snapshots and schemas. Keep it stable: renaming it
/// breaks every saved world and op log that uses it.
pub trait Component: Serialize + DeserializeOwned + schemars::JsonSchema + Clone + Send + Sync + 'static {
    const NAME: &'static str;
}

/// Type-erased facts about a registered component, used by ops, snapshots and the MCP schema tool.
#[derive(Clone)]
pub struct ComponentInfo {
    pub name: &'static str,
    pub type_name: &'static str,
    pub(crate) new_storage: fn() -> Box<dyn AnyStorage>,
    pub(crate) schema: fn() -> serde_json::Value,
}

impl ComponentInfo {
    pub fn of<T: Component>() -> Self {
        ComponentInfo {
            name: T::NAME,
            type_name: std::any::type_name::<T>(),
            new_storage: || Box::new(SparseSet::<T>::default()),
            schema: || serde_json::to_value(schemars::schema_for!(T)).unwrap_or_default(),
        }
    }

    /// The component's JSON schema, for agents that need to know what fields it takes.
    pub fn schema(&self) -> serde_json::Value {
        (self.schema)()
    }
}
