//! The platform's own preferences (Apple's `UserDefaults`), where [`velay_core::LocalSave`] keeps
//! the keys its `preferences` names: an earlier, native build of a game kept its settings there.
//! Elsewhere there are none, and those keys stay in the save file.

#[cfg(target_vendor = "apple")]
pub use apple::*;

#[cfg(not(target_vendor = "apple"))]
pub use none::*;

#[cfg(target_vendor = "apple")]
mod apple {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use objc2::AnyThread;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_foundation::{NSArray, NSData, NSDictionary, NSNumber, NSString, NSUserDefaults};
    use serde_json::{Map, Number, Value, json};
    use std::collections::BTreeMap;

    /// The app's own preferences, or the set named `suite`.
    fn defaults(suite: Option<&str>) -> Retained<NSUserDefaults> {
        suite
            .and_then(|s| NSUserDefaults::initWithSuiteName(NSUserDefaults::alloc(), Some(&NSString::from_str(s))))
            .unwrap_or_else(NSUserDefaults::standardUserDefaults)
    }

    /// The values of those of `names` that are set.
    pub fn read(suite: Option<&str>, names: &[String]) -> BTreeMap<String, Value> {
        let d = defaults(suite);
        names
            .iter()
            .filter_map(|name| {
                let value = d.objectForKey(&NSString::from_str(name))?;
                let json = to_json(&value);
                if json.is_none() {
                    log::warn!("preference {name} holds something JSON can't carry; left alone");
                }
                Some((name.clone(), json?))
            })
            .collect()
    }

    /// Sets the preference `name`, or removes it for `None` (and for a null).
    pub fn write(suite: Option<&str>, name: &str, value: Option<&Value>) {
        let (d, key) = (defaults(suite), NSString::from_str(name));
        match value.and_then(from_json) {
            // SAFETY: `from_json` makes only property-list objects, which is what a preference holds.
            Some(object) => unsafe { d.setObject_forKey(Some(&object), &key) },
            None => d.removeObjectForKey(&key),
        }
    }

    /// Removes the set named `suite` and everything in it (tests).
    #[cfg(test)]
    pub fn forget(suite: &str) {
        defaults(None).removePersistentDomainForName(&NSString::from_str(suite));
    }

    fn to_json(object: &AnyObject) -> Option<Value> {
        if let Some(s) = object.downcast_ref::<NSString>() {
            return Some(Value::String(s.to_string()));
        }
        if let Some(n) = object.downcast_ref::<NSNumber>() {
            // A stored Bool is an NSNumber too; its Objective-C type is `c` (or `B`), which no
            // number a preference holds has.
            return match n.encoding() {
                objc2::Encoding::Char | objc2::Encoding::Bool => Some(json!(n.as_bool())),
                objc2::Encoding::Float | objc2::Encoding::Double => Number::from_f64(n.as_f64()).map(Value::Number),
                _ => Some(json!(n.as_i64())),
            };
        }
        if let Some(d) = object.downcast_ref::<NSData>() {
            return Some(json!({"$data": BASE64.encode(d.to_vec())}));
        }
        if let Some(a) = object.downcast_ref::<NSArray>() {
            return Some(Value::Array(a.to_vec().iter().filter_map(|v| to_json(v)).collect()));
        }
        let m = object.downcast_ref::<NSDictionary>()?;
        let (keys, values) = m.to_vecs();
        let mut out = Map::new();
        for (k, v) in keys.iter().zip(&values) {
            if let (Some(k), Some(v)) = (k.downcast_ref::<NSString>(), to_json(v)) {
                out.insert(k.to_string(), v);
            }
        }
        Some(Value::Object(out))
    }

    fn from_json(value: &Value) -> Option<Retained<AnyObject>> {
        Some(match value {
            Value::Null => return None,
            Value::Bool(b) => NSNumber::new_bool(*b).into(),
            Value::Number(n) => match n.as_i64() {
                Some(i) => NSNumber::new_i64(i).into(),
                None => NSNumber::new_f64(n.as_f64()?).into(),
            },
            Value::String(s) => NSString::from_str(s).into(),
            Value::Array(a) => {
                let items: Vec<_> = a.iter().filter_map(from_json).collect();
                NSArray::from_retained_slice(&items).into()
            }
            Value::Object(m) => {
                if let (1, Some(Value::String(text))) = (m.len(), m.get("$data"))
                    && let Ok(bytes) = BASE64.decode(text)
                {
                    return Some(NSData::with_bytes(&bytes).into());
                }
                let (keys, values): (Vec<_>, Vec<_>) =
                    m.iter().filter_map(|(k, v)| Some((NSString::from_str(k), from_json(v)?))).unzip();
                let keys: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
                NSDictionary::from_retained_objects(&keys, &values).into()
            }
        })
    }
}

#[cfg(not(target_vendor = "apple"))]
mod none {
    use serde_json::Value;
    use std::collections::BTreeMap;

    /// No preferences here.
    pub fn read(_suite: Option<&str>, _names: &[String]) -> BTreeMap<String, Value> {
        BTreeMap::new()
    }

    /// No preferences here.
    pub fn write(_suite: Option<&str>, _name: &str, _value: Option<&Value>) {}
}
